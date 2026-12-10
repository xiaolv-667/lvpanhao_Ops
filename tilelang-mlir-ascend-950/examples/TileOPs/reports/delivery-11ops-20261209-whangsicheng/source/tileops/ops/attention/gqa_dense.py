"""GQADenseFwdOp -- dense (contiguous BSHD) grouped-query attention forward (NPU).

Ported from the GPU op ``GQADenseFwdOp``
(``{gpu_repo_root}/src/tileops/ops/attention/gqa/dense.py``).

By default the op computes causal attention,

    O = softmax(Q K^T / sqrt(D) + M_causal) V,

where ``M_causal`` is 0 on visible entries and ``-inf`` elsewhere, accumulated in
FP32 and returned in the input dtype.  Query heads are partitioned into
``H / H_kv`` groups of ``g = H / H_kv``; head ``h`` attends to KV head
``h // g``.  Query row ``i`` sits at KV position ``i + S_kv - S_q``
(bottom-right alignment), which the causal mask, the window bounds and the fused
rotation all read.  Every capability is opt-in through a constructor parameter,
the shapes of the tensors passed to ``forward``, or both:

| Capability | Enabled by |
| --- | --- |
| Attention without the causal mask | ``is_causal=False`` |
| Sliding-window visibility | ``window_size_left``, ``window_size_right`` |
| A custom score scale | ``sm_scale`` |
| A logit softcap | ``softcap`` |
| Rectangular attention, ``S_q != S_kv`` | Nothing to set; read from the shapes |
| RoPE fused into ``Q`` and ``K`` | ``pos_encoding_mode="rope"`` plus ``rope_cos``/``rope_sin`` on the call |

NPU adaptations (O1-O6):

- O1: input device validation goes through
  :func:`tileops.device.get_device_backend` (``is_device_tensor``) instead of
  ``tensor.is_cuda``.
- O2: no hard-coded ``device="cuda"`` -- the kernel is built for the call's
  shape and dtype and the device backend supplies the device.
- O3: no ``tune`` parameter (heuristic config selection only); the kernel
  constructor takes the call shape, ``dtype``, ``sm_scale``/``softcap`` and the
  fused-RoPE arguments.
- O4: ``get_sm_version`` is not imported; the architecture gate lives in
  ``Op._install_kernel_map`` (kernel ``supported_archs``).
- O5: no ``compile_boundary.register_instance`` (not used on NPU).
- O6: the op-specific flow is preserved -- the GPU op states the call as an
  ``AttentionCall`` and lets kernel selection dispatch on it
  (``kernel_for("gqa_dense", call)``) over the roster in ``kernel_types``; the
  NPU port keeps the same call description (``dense_call``) and the same
  dispatch point (``_get_or_create_kernel``, one kernel per call shape) but
  collapses the roster (K5): the CUDA decode/FP8 kernels are not migrated, so
  two keys remain -- ``gqa_dense`` (every query length) and
  ``gqa_dense_sliding_window`` (the windowed region).

Out of scope, as on the kernel side: FP8 ``float8_e4m3fn`` input with its
per-KV-head dequantization scales and the 16-bit ``out_dtype`` that names an FP8
call's output type.  The manifest entry states the same scope.
"""

from typing import Any, Dict, Optional

import torch

from tileops.device import get_device_backend
from tileops.kernels.attention.gqa_dense import (
    GQADenseSlidingWindowKernel,
    GQADenseWSKernel,
)
from tileops.kernels.kernel_base import Kernel
from tileops.ops.op_base import Op

__all__ = ["GQADenseFwdOp"]

_ATTENTION_DTYPES = (torch.float16, torch.bfloat16)
_POS_ENCODING_MODES = ("none", "rope")
_ROPE_LAYOUTS = ("neox", "interleaved")


def _score_softcap(softcap: Optional[float]) -> float:
    """Resolve the logit softcap; ``None`` disables it (GPU ``parameters.py``)."""
    if softcap is None:
        return 0.0
    if softcap < 0:
        raise ValueError("softcap must be non-negative")
    return softcap


def _rope_rotary_dim(dim: int, rotary_dim: Optional[int]) -> int:
    """Resolve the rotated width of a head (GPU ``parameters.py``)."""
    rotary_dim = dim if rotary_dim is None else rotary_dim
    if rotary_dim <= 0:
        raise ValueError("rotary_dim must be positive")
    if rotary_dim % 2 != 0:
        raise ValueError("rotary_dim must be even")
    if rotary_dim > dim:
        raise ValueError("rotary_dim must not exceed dim")
    return rotary_dim


def _visible_score_rows(
    q_len: int, kv_len: int, is_causal: bool, left: int, right: int
) -> tuple[int, int]:
    """``(scores, rows)`` a query length sees under bottom-right alignment.

    Ported from the GPU ``tileops.perf.formulas.visible_score_rows``: query ``i``
    sits at key position ``i + kv_len - q_len``, and ``left``/``right`` bound the
    window around it (``-1`` unlimited).  The unwindowed branch is the closed
    form; the windowed one walks the query rows, as the GPU function does.
    """
    if left < 0 and right < 0:
        if kv_len <= 0:
            return 0, 0
        if not is_causal:
            return q_len * kv_len, q_len
        rows = min(q_len, kv_len)
        return rows * kv_len - rows * (rows - 1) // 2, rows
    offset = kv_len - q_len
    total = rows = 0
    for i in range(q_len):
        position = i + offset
        if is_causal:
            hi = min(position, kv_len - 1)
        else:
            hi = min(position + right, kv_len - 1) if right >= 0 else kv_len - 1
        lo = max(0, position - left) if left >= 0 else 0
        if hi >= lo:
            total += hi - lo + 1
            rows += 1
    return total, rows


class GQADenseFwdOp(Op):
    """Grouped-query attention forward over dense Q/K/V.  Layout: BSHD.

    Every dimension is inferred from the ``forward`` tensors and none is fixed at
    construction, so one instance serves any shape; the kernels it builds are
    cached per call shape.

    Args:
        is_causal: Apply the causal mask, bottom-right aligned.
        window_size_left: Keys admitted left of the query row's KV position
            ``p_i``; ``-1`` means unlimited.
        window_size_right: Keys admitted right of ``p_i``; ``-1`` unlimited.
        sm_scale: Score scale ``alpha``; ``None`` resolves to ``D ** -0.5``.
        softcap: Positive cap ``c`` replacing each raw score ``z`` with
            ``c * tanh(z / c)``; ``None`` or ``0`` disables capping.
        pos_encoding_mode: ``"none"``, or ``"rope"`` to fuse the rotation into
            attention.
        rotary_dim: Rotated width of each head; even, at most ``D``, default the
            full head dimension.  Valid only with ``pos_encoding_mode="rope"``.
        rope_layout: ``"neox"`` (rotate split halves) or ``"interleaved"``
            (rotate adjacent pairs).
        kernel_map: Optional override for kernel dispatch.

    Raises:
        ValueError: ``softcap`` is negative, or an encoding mode / layout is
            unknown.
    """

    def __init__(
        self,
        is_causal: bool = True,
        window_size_left: int = -1,
        window_size_right: int = -1,
        sm_scale: Optional[float] = None,
        softcap: Optional[float] = None,
        pos_encoding_mode: str = "none",
        rotary_dim: Optional[int] = None,
        rope_layout: str = "neox",
        kernel_map: Optional[Dict[str, Kernel]] = None,
    ) -> None:
        if pos_encoding_mode not in _POS_ENCODING_MODES:
            raise ValueError(
                f"pos_encoding_mode must be one of {_POS_ENCODING_MODES}, "
                f"got {pos_encoding_mode!r}"
            )
        if rope_layout not in _ROPE_LAYOUTS:
            raise ValueError(f"rope_layout must be one of {_ROPE_LAYOUTS}, got {rope_layout!r}")
        if pos_encoding_mode != "rope" and rotary_dim is not None:
            raise ValueError("rotary_dim is valid only with pos_encoding_mode='rope'")
        self.is_causal = is_causal
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        # A ``None`` scale depends on D, so it stays None here and resolves when
        # a kernel is built for the current call.
        self.sm_scale = sm_scale
        self.softcap = _score_softcap(softcap)
        self.pos_encoding_mode = pos_encoding_mode
        self.rotary_dim = rotary_dim
        self.rope_layout = rope_layout
        self.dispatch_kernel(kernel_map)
        self._kernel_cache: Dict[tuple, Kernel] = {}
        self._last_call: Optional[Dict[str, Any]] = None

    @property
    def default_kernel_map(self) -> Dict[str, Kernel]:
        # K5: the GPU roster also holds ``gqa_dense_prefill``,
        # ``gqa_dense_decode``, ``gqa_dense_decode_bs1``,
        # ``gqa_dense_decode_long_context`` and the FP8 pair
        # (``gqa_dense_fp8`` / ``gqa_dense_fp8_decode``); NPU keeps the two
        # maintained regions.
        return {
            "gqa_dense": GQADenseWSKernel,
            "gqa_dense_sliding_window": GQADenseSlidingWindowKernel,
        }

    @property
    def uses_sliding_window(self) -> bool:
        """Whether either window bound restricts the call's visibility."""
        return self.window_size_left != -1 or self.window_size_right != -1

    def _validate(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rope_cos: Optional[torch.Tensor],
        rope_sin: Optional[torch.Tensor],
    ) -> None:
        """Check the manifest's dtype and shape rules (O1: via the device backend)."""
        backend = get_device_backend()
        named = {"q": q, "k": k, "v": v}
        if rope_cos is not None:
            named["rope_cos"] = rope_cos
        if rope_sin is not None:
            named["rope_sin"] = rope_sin
        for name, tensor in named.items():
            if not backend.is_device_tensor(tensor):
                raise ValueError(
                    f"{type(self).__name__} runs on {backend.name}; got {name} on "
                    f"{tensor.device}"
                )
        if q.dtype not in _ATTENTION_DTYPES:
            raise ValueError(
                f"q must be float16 or bfloat16 (the FP8 path is not migrated), got {q.dtype}"
            )
        for name, tensor in (("k", k), ("v", v)):
            if tensor.dtype != q.dtype:
                raise ValueError(f"{name} must share q's dtype {q.dtype}, got {tensor.dtype}")
        if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
            raise ValueError("q, k and v must be 4-D (B, S, H, D) / (B, S_kv, H_kv, D)")

        batch, seq_len_q, heads, dim = q.shape
        _, seq_len_kv, heads_kv, kv_dim = k.shape
        if tuple(v.shape) != tuple(k.shape):
            raise ValueError(f"v must be shaped like k {tuple(k.shape)}, got {tuple(v.shape)}")
        if kv_dim != dim:
            raise ValueError(f"k's head dim {kv_dim} must equal q's {dim}")
        if heads_kv <= 0 or heads % heads_kv != 0:
            raise ValueError(f"H ({heads}) must be divisible by H_kv ({heads_kv})")
        if self.window_size_left < -1 or self.window_size_right < -1:
            raise ValueError("window_size_left / window_size_right must be >= -1")
        if self.is_causal and seq_len_q > seq_len_kv:
            raise ValueError(f"causal attention requires S_q <= S_kv, got {seq_len_q} > {seq_len_kv}")
        if self.uses_sliding_window and seq_len_q != seq_len_kv:
            raise ValueError(
                "a sliding window scans one square sequence: S_q == S_kv, got "
                f"{seq_len_q} != {seq_len_kv}"
            )
        if self.sm_scale is not None and not (-float("inf") < self.sm_scale < float("inf")):
            raise ValueError(f"sm_scale must be finite, got {self.sm_scale}")

        rope_on = self.pos_encoding_mode == "rope"
        if rope_on:
            if rope_cos is None or rope_sin is None:
                raise ValueError("fused RoPE requires both rope_cos and rope_sin")
            if seq_len_q > seq_len_kv:
                raise ValueError(
                    f"fused RoPE requires S_q <= S_kv, got {seq_len_q} > {seq_len_kv}"
                )
            rotary_dim = _rope_rotary_dim(dim, self.rotary_dim)
            for name, table in (("rope_cos", rope_cos), ("rope_sin", rope_sin)):
                if table.dtype != q.dtype:
                    raise ValueError(f"{name} must share q's dtype {q.dtype}, got {table.dtype}")
                if table.dim() != 2:
                    raise ValueError(f"{name} must be 2-D (P, R // 2)")
                if table.shape[0] < seq_len_kv:
                    raise ValueError(
                        f"{name} must carry at least S_kv = {seq_len_kv} positions, "
                        f"got {table.shape[0]}"
                    )
                if table.shape[1] != rotary_dim // 2:
                    raise ValueError(
                        f"{name}'s second extent must be R // 2 = {rotary_dim // 2}, "
                        f"got {table.shape[1]}"
                    )
        elif rope_cos is not None or rope_sin is not None:
            raise ValueError("rope_cos / rope_sin are valid only with pos_encoding_mode='rope'")

    def dense_call(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rope_cos: Optional[torch.Tensor],
    ) -> Dict[str, Any]:
        """State what one contiguous call is (the GPU ``AttentionCall``'s fields).

        On NPU it is the cache key of :meth:`_get_or_create_kernel`, the kernel
        selection input and the roofline's shape record.
        """
        batch, seq_len_q, heads, dim = q.shape
        _, seq_len_kv, heads_kv, _ = k.shape
        rope_on = self.pos_encoding_mode == "rope"
        return {
            "batch": int(batch),
            "seq_len_q": int(seq_len_q),
            "seq_len_kv": int(seq_len_kv),
            "heads": int(heads),
            "heads_kv": int(heads_kv),
            "dim": int(dim),
            "dtype": q.dtype,
            "fuse_rope": rope_on,
            "max_position": int(rope_cos.shape[0]) if rope_cos is not None else 1,
            "rotary_dim": _rope_rotary_dim(dim, self.rotary_dim) if rope_on else 0,
        }

    def _kernel_key(self, call: Dict[str, Any]) -> str:
        """Pick the region's kernel key: the windowed or the dense program."""
        return "gqa_dense_sliding_window" if self.uses_sliding_window else "gqa_dense"

    def _get_or_create_kernel(self, call: Dict[str, Any]) -> Kernel:
        """Return the kernel for this call shape, building it once."""
        key = (
            self._kernel_key(call),
            call["batch"],
            call["seq_len_q"],
            call["seq_len_kv"],
            call["heads"],
            call["heads_kv"],
            call["dim"],
            call["dtype"],
            self.is_causal,
            self.sm_scale,
            self.softcap,
            call["fuse_rope"],
            call["max_position"],
            call["rotary_dim"],
            self.rope_layout,
        )
        kernel = self._kernel_cache.get(key)
        if kernel is not None:
            return kernel
        rope_args = {
            "fuse_rope": call["fuse_rope"],
            "max_position": call["max_position"],
            "rotary_dim": call["rotary_dim"],
            "rope_layout": self.rope_layout,
        }
        if self.uses_sliding_window:
            # The windowed program takes one square sequence length.
            kernel = self.kernel_map["gqa_dense_sliding_window"](
                call["batch"],
                call["heads"],
                call["heads_kv"],
                call["seq_len_q"],
                call["dim"],
                self.is_causal,
                self.window_size_left,
                self.window_size_right,
                call["dtype"],
                sm_scale=self.sm_scale,
                softcap=self.softcap,
                **rope_args,
            )
        else:
            kernel = self.kernel_map["gqa_dense"](
                call["batch"],
                call["heads"],
                call["heads_kv"],
                call["seq_len_q"],
                call["seq_len_kv"],
                call["dim"],
                self.is_causal,
                call["dtype"],
                sm_scale=self.sm_scale,
                softcap=self.softcap,
                **rope_args,
            )
        self._kernel_cache[key] = kernel
        return kernel

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run dense GQA attention over one set of Q/K/V tensors.

        Q, K and V are laid out row-major in BSHD axis order, so the head
        dimension is the contiguous one.  Every input must be on the same device
        as ``q``; a non-contiguous input is copied to a contiguous one before the
        kernel runs.

        Args:
            q: Queries, ``(B, S_q, H, D)``; float16 or bfloat16.
            k: Keys, ``(B, S_kv, H_kv, D)``, same dtype as ``q``.
            v: Values, the same shape and dtype as ``k``.
            rope_cos: RoPE cosine table, ``(P, R // 2)`` with ``P >= S_kv`` and
                ``R`` = ``rotary_dim``, in the input dtype.  The two tables are
                required together with ``pos_encoding_mode="rope"`` and invalid
                otherwise.
            rope_sin: RoPE sine table, the same layout, shape and dtype.

        Returns:
            The attention output, ``(B, S_q, H, D)``, laid out like ``q`` and
            contiguous, in the input dtype.

        Raises:
            ValueError: Shapes, dtypes, devices or optional-input combinations
                violate the contract above.
        """
        tensors = tuple(
            tensor.contiguous() if tensor is not None else None
            for tensor in (q, k, v, rope_cos, rope_sin)
        )
        q, k, v, rope_cos, rope_sin = tensors
        self._validate(q, k, v, rope_cos, rope_sin)
        call = self.dense_call(q, k, v, rope_cos)
        kernel = self._get_or_create_kernel(call)
        self._last_call = call
        self.dtype = call["dtype"]
        return kernel(q, k, v, rope_cos, rope_sin)

    def eval_roofline(self) -> tuple[int, int]:
        """Return ``(flops, bytes)`` for the last call this op ran.

        Ported from the GPU repo's
        ``tileops.perf.formulas.gqa_dense_fwd_roofline``: per visible score a QK
        contraction over ``D`` and a PV contraction over ``D`` (2 FLOP per
        multiply-add), the softmax's 5 ops and, under a softcap, the cap's 3; per
        output element the normalizing divide.  The visible scores are counted
        under bottom-right alignment, with the window and the causal mask.  Every
        tensor moves once; a fused-RoPE call also reads its two tables.
        """
        if self._last_call is None:
            raise RuntimeError(
                "GQADenseFwdOp.eval_roofline() needs a call: shapes come from the "
                "tensors, so run forward() first."
            )
        call = self._last_call
        dim = call["dim"]
        scores, rows = _visible_score_rows(
            call["seq_len_q"],
            call["seq_len_kv"],
            self.is_causal,
            self.window_size_left,
            self.window_size_right,
        )
        per_score = 2 * dim + 2 * dim + 5 + (3 if self.softcap > 0 else 0)
        flops = call["batch"] * call["heads"] * (scores * per_score + rows * dim)

        elem_bytes = call["dtype"].itemsize
        q_elems = call["batch"] * call["seq_len_q"] * call["heads"] * dim
        kv_elems = call["batch"] * call["seq_len_kv"] * call["heads_kv"] * dim
        # q, k, v read and o written; the rotation reads both tables once.
        moved_elems = 2 * q_elems + 2 * kv_elems
        if call["fuse_rope"]:
            moved_elems += 2 * call["max_position"] * (call["rotary_dim"] // 2)
        return int(flops), int(moved_elems * elem_bytes)
