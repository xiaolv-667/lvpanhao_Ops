#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/nd2nz_copy.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void _bwd_main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  vector_f32 _p32[1];
  vector_f32 _nl[1];
  vector_bool _m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool _m16 = asc_create_mask_b16(PAT_ALL);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  _nl[0] = simd_inst::vneg(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[47808])), 0), v, MODE_ZEROING);
  for (int32_t _i = 0; _i < 48; ++_i) {
    _p32[0] = _nl[0];
    simd_inst::vaxpy((&(_p32[0])), simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_i * 64) + 19968)])), 0), float(0x1.279a74590331cp-4f/*7.216878e-02*/), v, MODE_ZEROING);
    _p32[0] = simd_inst::vexp(_p32[0], _m32, MODE_ZEROING);
    simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(_p32[0], _m16, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((_i * 64) + 89472)])), 0, _m32);
    simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(_p32[0], simd_inst::vsub(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_i * 64) + 23040)])), 0), simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[47872])), 0), _m32, MODE_ZEROING), _m32, MODE_ZEROING), _m16, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((_i * 64) + 92544)])), 0, _m32);
  }
}

__simt_vf__ __launch_bounds__(128) inline void _bwd_main_kernel_simt_vf_0(int64_t sid_1, int32_t n0_1, int32_t len_kv_1, int32_t i_1, int32_t len_q_1, __ubuf__ uint8_t* buf_dyn_shmem) {
  #pragma unroll
  for (int32_t i = 0; i < 24; ++i) {
    bool vis = ((((((((int32_t)sid_1) * 48) + (i * 2)) + (((int32_t)threadIdx.x) >> 6)) + n0_1) < len_kv_1) & ((((i_1 * 192) + (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) + (((int32_t)threadIdx.x) & 63)) < len_q_1));
    bool vis_1 = (vis & (((((((int32_t)sid_1) * 48) + (i * 2)) + (((int32_t)threadIdx.x) >> 6)) + n0_1) <= (((((i_1 * 192) + (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) + len_kv_1) + (((int32_t)threadIdx.x) & 63)) - len_q_1)));
    float p = expf(((((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 19968)] * float(0x1.279a74590331cp-4f/*7.216878e-02*/)) - ((__ubuf__ float*)buf_dyn_shmem)[((((int32_t)threadIdx.x) & 63) + 47808)]));
    float condval;
    if (vis_1) {
      condval = p;
    } else {
      condval = float(0x0p+0f/*0.000000e+00*/);
    }
    ((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 89472)] = ((bfloat16_t)condval);
    float condval_1;
    if (vis_1) {
      condval_1 = p;
    } else {
      condval_1 = float(0x0p+0f/*0.000000e+00*/);
    }
    ((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 92544)] = ((bfloat16_t)(condval_1 * (((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 23040)] - ((__ubuf__ float*)buf_dyn_shmem)[((((int32_t)threadIdx.x) & 63) + 47872)])));
  }
}

__simd_vf__ inline void _bwd_main_kernel_simd_vf_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  vector_f32 _p32[1];
  vector_f32 _nl[1];
  vector_bool _m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool _m16 = asc_create_mask_b16(PAT_ALL);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  _nl[0] = simd_inst::vneg(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[47936])), 0), v, MODE_ZEROING);
  for (int32_t _i = 0; _i < 48; ++_i) {
    _p32[0] = _nl[0];
    simd_inst::vaxpy((&(_p32[0])), simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_i * 64) + 26112)])), 0), float(0x1.279a74590331cp-4f/*7.216878e-02*/), v, MODE_ZEROING);
    _p32[0] = simd_inst::vexp(_p32[0], _m32, MODE_ZEROING);
    simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(_p32[0], _m16, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((_i * 64) + 89472)])), 0, _m32);
    simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(_p32[0], simd_inst::vsub(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_i * 64) + 29184)])), 0), simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[48000])), 0), _m32, MODE_ZEROING), _m32, MODE_ZEROING), _m16, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((_i * 64) + 92544)])), 0, _m32);
  }
}

__simt_vf__ __launch_bounds__(128) inline void _bwd_main_kernel_simt_vf_1(int64_t sid_1, int32_t n0_1, int32_t len_kv_1, int32_t i_1, int32_t len_q_1, __ubuf__ uint8_t* buf_dyn_shmem) {
  #pragma unroll
  for (int32_t i = 0; i < 24; ++i) {
    bool vis = ((((((((int32_t)sid_1) * 48) + (i * 2)) + (((int32_t)threadIdx.x) >> 6)) + n0_1) < len_kv_1) & (((((i_1 * 192) + (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) + (((int32_t)threadIdx.x) & 63)) + 64) < len_q_1));
    bool vis_1 = (vis & (((((((int32_t)sid_1) * 48) + (i * 2)) + (((int32_t)threadIdx.x) >> 6)) + n0_1) <= ((((((i_1 * 192) + (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) + len_kv_1) + (((int32_t)threadIdx.x) & 63)) + 64) - len_q_1)));
    float p = expf(((((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 26112)] * float(0x1.279a74590331cp-4f/*7.216878e-02*/)) - ((__ubuf__ float*)buf_dyn_shmem)[((((int32_t)threadIdx.x) & 63) + 47936)]));
    float condval;
    if (vis_1) {
      condval = p;
    } else {
      condval = float(0x0p+0f/*0.000000e+00*/);
    }
    ((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 89472)] = ((bfloat16_t)condval);
    float condval_1;
    if (vis_1) {
      condval_1 = p;
    } else {
      condval_1 = float(0x0p+0f/*0.000000e+00*/);
    }
    ((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 92544)] = ((bfloat16_t)(condval_1 * (((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 29184)] - ((__ubuf__ float*)buf_dyn_shmem)[((((int32_t)threadIdx.x) & 63) + 48000)])));
  }
}

__simd_vf__ inline void _bwd_main_kernel_simd_vf_2(__ubuf__ uint8_t* buf_dyn_shmem) {
  vector_f32 _p32[1];
  vector_f32 _nl[1];
  vector_bool _m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool _m16 = asc_create_mask_b16(PAT_ALL);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  _nl[0] = simd_inst::vneg(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[48064])), 0), v, MODE_ZEROING);
  for (int32_t _i = 0; _i < 48; ++_i) {
    _p32[0] = _nl[0];
    simd_inst::vaxpy((&(_p32[0])), simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_i * 64) + 19968)])), 0), float(0x1.279a74590331cp-4f/*7.216878e-02*/), v, MODE_ZEROING);
    _p32[0] = simd_inst::vexp(_p32[0], _m32, MODE_ZEROING);
    simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(_p32[0], _m16, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((_i * 64) + 89472)])), 0, _m32);
    simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(_p32[0], simd_inst::vsub(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_i * 64) + 23040)])), 0), simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[48128])), 0), _m32, MODE_ZEROING), _m32, MODE_ZEROING), _m16, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((_i * 64) + 92544)])), 0, _m32);
  }
}

__simt_vf__ __launch_bounds__(128) inline void _bwd_main_kernel_simt_vf_2(int64_t sid_1, int32_t n0_1, int32_t len_kv_1, int32_t i_1, int32_t len_q_1, __ubuf__ uint8_t* buf_dyn_shmem) {
  #pragma unroll
  for (int32_t i = 0; i < 24; ++i) {
    bool vis = ((((((((int32_t)sid_1) * 48) + (i * 2)) + (((int32_t)threadIdx.x) >> 6)) + n0_1) < len_kv_1) & (((((i_1 * 192) + (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) + (((int32_t)threadIdx.x) & 63)) + 128) < len_q_1));
    bool vis_1 = (vis & (((((((int32_t)sid_1) * 48) + (i * 2)) + (((int32_t)threadIdx.x) >> 6)) + n0_1) <= ((((((i_1 * 192) + (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) + len_kv_1) + (((int32_t)threadIdx.x) & 63)) + 128) - len_q_1)));
    float p = expf(((((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 19968)] * float(0x1.279a74590331cp-4f/*7.216878e-02*/)) - ((__ubuf__ float*)buf_dyn_shmem)[((((int32_t)threadIdx.x) & 63) + 48064)]));
    float condval;
    if (vis_1) {
      condval = p;
    } else {
      condval = float(0x0p+0f/*0.000000e+00*/);
    }
    ((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 89472)] = ((bfloat16_t)condval);
    float condval_1;
    if (vis_1) {
      condval_1 = p;
    } else {
      condval_1 = float(0x0p+0f/*0.000000e+00*/);
    }
    ((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 92544)] = ((bfloat16_t)(condval_1 * (((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 23040)] - ((__ubuf__ float*)buf_dyn_shmem)[((((int32_t)threadIdx.x) & 63) + 48128)])));
  }
}

__simt_vf__ __launch_bounds__(128) inline void _bwd_main_kernel_simt_vf_3(__ubuf__ uint8_t* buf_dyn_shmem) {
  #pragma unroll
  for (int32_t i = 0; i < 36; ++i) {
    bfloat16_t out_k_local_cast[2];
    float tail_u_local_cast_1[2];
    *(float2*)(tail_u_local_cast_1 + 0) = *(__ubuf__ float2*)(((__ubuf__ float*)buf_dyn_shmem) + ((i * 256) + (((int32_t)threadIdx.x) * 2)));
    float broadcast_var = float(0x1.279a74590331cp-4f/*7.216878e-02*/);
    uint1 _;
      float2 v_ = *(float2*)(tail_u_local_cast_1 + 0) * make_float2(broadcast_var, broadcast_var);
      (reinterpret_cast<bfloat16x2_t*>(&_))[0] = __float22bfloat162_rn(((float2*)(&v_))[0]);
    *(uint1*)(out_k_local_cast + 0) = _;
    *(__ubuf__ uint1*)(((__ubuf__ bfloat16_t*)buf_dyn_shmem) + (((i * 256) + (((int32_t)threadIdx.x) * 2)) + 30720)) = *(uint1*)(out_k_local_cast + 0);
  }
  #pragma unroll
  for (int32_t i_1 = 0; i_1 < 24; ++i_1) {
    bfloat16_t out_v_local_cast_2[2];
    float tailv_u_local_cast_3[2];
    *(float2*)(tailv_u_local_cast_3 + 0) = *(__ubuf__ float2*)(((__ubuf__ float*)buf_dyn_shmem) + (((i_1 * 256) + (((int32_t)threadIdx.x) * 2)) + 9216));
    uint1 __1;
      float2 v__1 = *(float2*)(tailv_u_local_cast_3 + 0);
      (reinterpret_cast<bfloat16x2_t*>(&__1))[0] = __float22bfloat162_rn(((float2*)(&v__1))[0]);
    *(uint1*)(out_v_local_cast_2 + 0) = __1;
    *(__ubuf__ uint1*)(((__ubuf__ bfloat16_t*)buf_dyn_shmem) + (((i_1 * 256) + (((int32_t)threadIdx.x) * 2)) + 64512)) = *(uint1*)(out_v_local_cast_2 + 0);
  }
}

__simt_vf__ __launch_bounds__(128) inline void _bwd_main_kernel_simt_vf_4(int32_t h_1, int64_t sid_1, int32_t kv_start_1, int32_t n0_1, int32_t len_kv_1, int32_t total_kv, __gm__ bfloat16_t* dk, __ubuf__ uint8_t* buf_dyn_shmem, __gm__ bfloat16_t* dv) {
  if (0 <= h_1) {
    #pragma unroll
    for (int32_t i = 0; i < 72; ++i) {
      if (((((((int32_t)sid_1) * 48) + (((i * 2) + (((int32_t)threadIdx.x) >> 6)) / 3)) + kv_start_1) + n0_1) < (kv_start_1 + len_kv_1)) {
        if (0 <= ((((((int32_t)sid_1) * 48) + (((i * 2) + (((int32_t)threadIdx.x) >> 6)) / 3)) + kv_start_1) + n0_1)) {
          if (((((((int32_t)sid_1) * 48) + (((i * 2) + (((int32_t)threadIdx.x) >> 6)) / 3)) + kv_start_1) + n0_1) < total_kv) {
            dk[((((((sid_1 * (int64_t)36864) + ((((((int64_t)i) * (int64_t)2) + (((int64_t)((int32_t)threadIdx.x)) >> (int64_t)6)) / (int64_t)3) * (int64_t)768)) + (((int64_t)kv_start_1) * (int64_t)768)) + (((int64_t)n0_1) * (int64_t)768)) + (((int64_t)h_1) * (int64_t)192)) + (((((int64_t)i) * (int64_t)128) + ((int64_t)((int32_t)threadIdx.x))) % (int64_t)192))] = ((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 30720)];
          }
        }
      }
    }
    #pragma unroll
    for (int32_t i_1 = 0; i_1 < 48; ++i_1) {
      if (((((((int32_t)sid_1) * 48) + kv_start_1) + n0_1) + i_1) < (kv_start_1 + len_kv_1)) {
        if (0 <= ((((((int32_t)sid_1) * 48) + kv_start_1) + n0_1) + i_1)) {
          if (((((((int32_t)sid_1) * 48) + kv_start_1) + n0_1) + i_1) < total_kv) {
            dv[((((((sid_1 * (int64_t)24576) + (((int64_t)kv_start_1) * (int64_t)512)) + (((int64_t)n0_1) * (int64_t)512)) + (((int64_t)i_1) * (int64_t)512)) + (((int64_t)h_1) * (int64_t)128)) + ((int64_t)((int32_t)threadIdx.x)))] = ((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((int64_t)i_1) * (int64_t)128) + ((int64_t)((int32_t)threadIdx.x))) + (int64_t)64512)];
          }
        }
      }
    }
  }
}

extern "C" __global__ __mix__(1, 2) void _bwd_main_kernel(__gm__ int32_t* cu_kv, __gm__ int32_t* cu_q, __gm__ float* delta, __gm__ bfloat16_t* dk, __gm__ bfloat16_t* dout, __gm__ float* dq_acc, __gm__ bfloat16_t* dv, __gm__ int32_t* h_off, __gm__ bfloat16_t* k, __gm__ float* lse, __gm__ bfloat16_t* q, __gm__ bfloat16_t* v, int32_t total_kv, int32_t total_q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ uint8_t *buf_dyn_l0c = (__cc__ uint8_t *)0;
  __cb__ uint8_t *buf_dyn_l0b = (__cb__ uint8_t *)0;
  __ca__ uint8_t *buf_dyn_l0a = (__ca__ uint8_t *)0;
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t cnt[1];
  int32_t req[1];
  int32_t n0_l[1];
  int32_t live[1];
  if ASC_IS_AIC {
    asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(0));
    asc_sync_intra_arrive(PIPE_MTE1, 0);
    asc_sync_intra_arrive(PIPE_MTE1, 16);
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_intra_arrive(PIPE_MTE1, 1);
    asc_sync_intra_arrive(PIPE_MTE1, 17);
    asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(1));
    asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(2));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(3));
    int32_t h = (h_off[0] + (((int32_t)block_idx) & 1));
    if (h < 4) {
      cnt[0] = 0;
      req[0] = 0;
      n0_l[0] = 0;
      for (int32_t g = 0; g < 3; ++g) {
        int32_t nt = ((((cu_kv[(g + 1)] + 95) - cu_kv[g]) / 96) + ((((cu_kv[(g + 1)] + 95) - cu_kv[g]) % 96) >> 31));
        bool __cond_0 = ((cnt[0] <= (((int32_t)block_idx) >> 1)) & ((((int32_t)block_idx) >> 1) < (cnt[0] + nt)));
        if (__cond_0) {
          req[0] = g;
          n0_l[0] = (((((int32_t)block_idx) >> 1) * 96) - (cnt[0] * 96));
        }
        cnt[0] = (cnt[0] + nt);
      }
      int32_t condval;
      if (((((int32_t)block_idx) >> 1) < cnt[0])) {
        condval = 1;
      } else {
        condval = 0;
      }
      live[0] = condval;
    }
    int8_t __cond_9 = ((int8_t)(bool)0);
    if (h < 4) {
      __cond_9 = ((int8_t)(live[0] == 1));
    }
    int32_t n0 = 0;
    if (h < 4) {
      if ((bool)__cond_9) {
        n0 = n0_l[0];
      }
    }
    int32_t q_start = 0;
    if (h < 4) {
      if ((bool)__cond_9) {
        int32_t condval_1;
        if (((0 <= req[0]) && (req[0] < 4))) {
          condval_1 = cu_q[req[(int64_t)0]];
        } else {
          condval_1 = 0;
        }
        q_start = condval_1;
      }
    }
    int32_t kv_start = 0;
    if (h < 4) {
      if ((bool)__cond_9) {
        int32_t condval_2;
        if (((0 <= req[0]) && (req[0] < 4))) {
          condval_2 = cu_kv[req[(int64_t)0]];
        } else {
          condval_2 = 0;
        }
        kv_start = condval_2;
      }
    }
    int32_t len_q = 0;
    if (h < 4) {
      if ((bool)__cond_9) {
        int32_t condval_3;
        if (((-1 <= req[0]) && (req[0] < 3))) {
          condval_3 = cu_q[(((int64_t)req[(int64_t)0]) + (int64_t)1)];
        } else {
          condval_3 = 0;
        }
        len_q = (condval_3 - q_start);
      }
    }
    int32_t len_kv = 0;
    if (h < 4) {
      if ((bool)__cond_9) {
        int32_t condval_4;
        if (((-1 <= req[0]) && (req[0] < 3))) {
          condval_4 = cu_kv[(((int64_t)req[(int64_t)0]) + (int64_t)1)];
        } else {
          condval_4 = 0;
        }
        len_kv = (condval_4 - kv_start);
      }
      if ((bool)__cond_9) {
        if (0 < ((total_kv - kv_start) - n0)) {
          asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(96), 0);
          asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(k[(((((int64_t)kv_start) * (int64_t)768) + (((int64_t)n0) * (int64_t)768)) + (((int64_t)h) * (int64_t)192))])), 1536, static_cast<asc_load_l2_cache_mode>(0), min(96, max(((total_kv - kv_start) - n0), 0)), 192, 0, 0);
        }
      }
      if ((bool)__cond_9) {
        asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1) + (min(96, max(((total_kv - kv_start) - n0), 0)) * 32)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>(12), .blk_num = static_cast<uint64_t>(max(0, (96 - max(((total_kv - kv_start) - n0), 0)))), .dst_gap = static_cast<uint64_t>((96 - max(0, (96 - max(((total_kv - kv_start) - n0), 0)))))});
      }
      if ((bool)__cond_9) {
        if (0 < ((total_kv - kv_start) - n0)) {
          asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(96), 0);
          asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 36864), (&(v[(((((int64_t)kv_start) * (int64_t)512) + (((int64_t)n0) * (int64_t)512)) + (((int64_t)h) * (int64_t)128))])), 1024, static_cast<asc_load_l2_cache_mode>(0), min(96, max(((total_kv - kv_start) - n0), 0)), 128, 0, 0);
        }
      }
      if ((bool)__cond_9) {
        asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 36864) + (min(96, max(((total_kv - kv_start) - n0), 0)) * 32)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>(8), .blk_num = static_cast<uint64_t>(max(0, (96 - max(((total_kv - kv_start) - n0), 0)))), .dst_gap = static_cast<uint64_t>((96 - max(0, (96 - max(((total_kv - kv_start) - n0), 0)))))});
      }
      if ((bool)__cond_9) {
        if (0 < ((total_kv - kv_start) - n0)) {
          asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(192), 0);
          asc_copy_gm2l1_dn2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432), (&(k[(((((int64_t)kv_start) * (int64_t)768) + (((int64_t)n0) * (int64_t)768)) + (((int64_t)h) * (int64_t)192))])), 1536, static_cast<asc_load_l2_cache_mode>(0), 192, min(96, max(((total_kv - kv_start) - n0), 0)), 0, 0);
        }
      }
      if ((bool)__cond_9) {
        asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432) + (((min(96, max(((total_kv - kv_start) - n0), 0)) + 15) >> 4) * 6144)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>((6 - ((min(96, max(((total_kv - kv_start) - n0), 0)) + 15) >> 4))), .blk_num = static_cast<uint64_t>(192), .dst_gap = static_cast<uint64_t>(0)});
      }
    }
    asc_lock(PIPE_MTE2, 0, ASC_LOCK_NON_BLOCK);
    asc_unlock(PIPE_MTE2, 0, ASC_LOCK_NON_BLOCK);
    asc_lock(PIPE_MTE1, 0, ASC_LOCK_BLOCK);
    asc_unlock(PIPE_MTE1, 0, ASC_LOCK_BLOCK);
    if (h < 4) {
      if ((bool)__cond_9) {
        for (int32_t i = 0; i < ((max((((len_q + 63) >> 6) - max(0, (((n0 + len_q) - len_kv) >> 6))), 1) + 2) / 3); ++i) {
          bool __cond_1 = ((((i * 3) + max(0, (((n0 + len_q) - len_kv) >> 6))) + 1) < ((len_q + 63) >> 6));
          bool __cond_2 = ((((i * 3) + max(0, (((n0 + len_q) - len_kv) >> 6))) + 2) < ((len_q + 63) >> 6));
          asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2));
          if (0 < (((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192))) {
            asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
            asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 49152), (&(q[((((((int64_t)i) * (int64_t)147456) + (max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6)) * (int64_t)49152)) + (((int64_t)q_start) * (int64_t)768)) + (((int64_t)h) * (int64_t)192))])), 1536, static_cast<asc_load_l2_cache_mode>(0), min(64, max((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)), 192, 0, 0);
          }
          asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 49152) + (min(64, max((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)) * 32)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>(12), .blk_num = static_cast<uint64_t>(max(0, (64 - max((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)))), .dst_gap = static_cast<uint64_t>((64 - max(0, (64 - max((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)))))});
          asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6));
          if (0 < (((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192))) {
            asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
            asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 86016), (&(dout[((((((int64_t)i) * (int64_t)98304) + (max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6)) * (int64_t)32768)) + (((int64_t)q_start) * (int64_t)512)) + (((int64_t)h) * (int64_t)128))])), 1024, static_cast<asc_load_l2_cache_mode>(0), min(64, max((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)), 128, 0, 0);
          }
          asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 86016) + (min(64, max((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)) * 32)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>(8), .blk_num = static_cast<uint64_t>(max(0, (64 - max((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)))), .dst_gap = static_cast<uint64_t>((64 - max(0, (64 - max((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)))))});
          asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(5));
          if (0 < (((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192))) {
            asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
            asc_copy_gm2l1_dn2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 94208), (&(dout[((((((int64_t)i) * (int64_t)98304) + (max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6)) * (int64_t)32768)) + (((int64_t)q_start) * (int64_t)512)) + (((int64_t)h) * (int64_t)128))])), 1024, static_cast<asc_load_l2_cache_mode>(0), 128, min(64, max((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)), 0, 0);
          }
          asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 94208) + (((min(64, max((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)) + 15) >> 4) * 4096)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>((4 - ((min(64, max((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)) + 15) >> 4))), .blk_num = static_cast<uint64_t>(128), .dst_gap = static_cast<uint64_t>(0)});
          asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(4));
          asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1), 0, 0, 6, 12, 6, 6);
          asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6));
          asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 49152), 0, 0, 4, 12, 4, 4);
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
          asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(2));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
          asc_mmad(((__cc__ float*)buf_dyn_l0c + 43008), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), 96, 192, 64, 0, 1, 0, (bool)1);
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
          asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(4));
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 36864), 0, 0, 6, 8, 6, 6);
          asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(5));
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
          asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 86016), 0, 0, 4, 8, 4, 4);
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
          asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(1));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
          asc_mmad(((__cc__ float*)buf_dyn_l0c + 49152), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), 96, 128, 64, 0, 1, 0, (bool)1);
          asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(3));
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          asc_sync_intra_wait(PIPE_FIX, 20);
          asc_sync_intra_wait(PIPE_FIX, 4);
          asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(4));
          asc_set_l0c_copy_nz_para(1, 0, 0);
          asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[19968])), ((__cc__ float*)buf_dyn_l0c + 43008), 64, 96, 64, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
          asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(6));
          asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(3));
          asc_set_l0c_copy_nz_para(1, 0, 0);
          asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[23040])), ((__cc__ float*)buf_dyn_l0c + 49152), 64, 96, 64, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
          asc_sync_intra_arrive(PIPE_FIX, 13);
          asc_sync_intra_arrive(PIPE_FIX, 29);
          asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(4));
          asc_sync_intra_wait(PIPE_MTE1, 19);
          asc_sync_intra_wait(PIPE_MTE1, 3);
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (0 < i) {
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 159744), 0, 0, 6, 4, 6, 6);
          }
          asc_sync_intra_arrive(PIPE_MTE1, 10);
          asc_sync_intra_arrive(PIPE_MTE1, 26);
          if (0 < i) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 126976), 0, 0, 8, 4, 8, 8);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          if (0 < i) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 30720), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 128, 0, 1, 0, (bool)0);
          }
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          asc_sync_intra_wait(PIPE_MTE1, 18);
          asc_sync_intra_wait(PIPE_MTE1, 2);
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (0 < i) {
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 165888), 0, 0, 6, 4, 6, 6);
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 73728), 0, 0, 4, 12, 4, 12);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(4));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          if (0 < i) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 192, 0, 1, 0, (bool)0);
          }
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (0 < i) {
            asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 165888), 0, 0, 6, 4, 6, 4);
          }
          asc_sync_intra_arrive(PIPE_MTE1, 9);
          asc_sync_intra_arrive(PIPE_MTE1, 25);
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (0 < i) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432), 0, 0, 12, 6, 12, 12);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(0));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          if (0 < i) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 18432), ((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cb__ bfloat16_t*)buf_dyn_l0b), 64, 96, 192, 0, 1, 0, (bool)1);
          }
          asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
          if (0 < i) {
            asc_set_atomic_add_float();
          }
          asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
          if (0 < i) {
            if (-64 < (((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192))) {
              asc_set_l0c_copy_nz_para(1, 0, 0);
              asc_copy_l0c2gm((&(dq_acc[(((((((int64_t)i) * (int64_t)147456) + (max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6)) * (int64_t)49152)) + (((int64_t)q_start) * (int64_t)768)) + (((int64_t)h) * (int64_t)192)) - (int64_t)49152)])), ((__cc__ float*)buf_dyn_l0c + 18432), 192, min(64, max(((((total_q + 64) - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)), 768, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
            }
          }
          asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(3));
          if (0 < i) {
            asc_set_atomic_none();
          }
          bool __cond_4 = ((((i * 3) + max(0, (((n0 + len_q) - len_kv) >> 6))) + 1) < ((len_q + 63) >> 6));
          if (__cond_1) {
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
          }
          if (__cond_4) {
            if (64 < (((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192))) {
              asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
              asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 61440), (&(q[(((((((int64_t)i) * (int64_t)147456) + (max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6)) * (int64_t)49152)) + (((int64_t)q_start) * (int64_t)768)) + (((int64_t)h) * (int64_t)192)) + (int64_t)49152)])), 1536, static_cast<asc_load_l2_cache_mode>(0), min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 64), 0)), 192, 0, 0);
            }
            asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 61440) + (min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 64), 0)) * 32)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>(12), .blk_num = static_cast<uint64_t>(max(0, (64 - max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 64), 0)))), .dst_gap = static_cast<uint64_t>((64 - max(0, (64 - max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 64), 0)))))});
          }
          if (__cond_1) {
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(3));
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(3));
          }
          if (__cond_4) {
            if (64 < (((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192))) {
              asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
              asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 102400), (&(dout[(((((((int64_t)i) * (int64_t)98304) + (max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6)) * (int64_t)32768)) + (((int64_t)q_start) * (int64_t)512)) + (((int64_t)h) * (int64_t)128)) + (int64_t)32768)])), 1024, static_cast<asc_load_l2_cache_mode>(0), min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 64), 0)), 128, 0, 0);
            }
            asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 102400) + (min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 64), 0)) * 32)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>(8), .blk_num = static_cast<uint64_t>(max(0, (64 - max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 64), 0)))), .dst_gap = static_cast<uint64_t>((64 - max(0, (64 - max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 64), 0)))))});
          }
          if (__cond_1) {
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2));
          }
          if (__cond_4) {
            if (64 < (((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192))) {
              asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
              asc_copy_gm2l1_dn2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 110592), (&(dout[(((((((int64_t)i) * (int64_t)98304) + (max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6)) * (int64_t)32768)) + (((int64_t)q_start) * (int64_t)512)) + (((int64_t)h) * (int64_t)128)) + (int64_t)32768)])), 1024, static_cast<asc_load_l2_cache_mode>(0), 128, min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 64), 0)), 0, 0);
            }
            asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 110592) + (((min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 64), 0)) + 15) >> 4) * 4096)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>((4 - ((min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 64), 0)) + 15) >> 4))), .blk_num = static_cast<uint64_t>(128), .dst_gap = static_cast<uint64_t>(0)});
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1), 0, 0, 6, 12, 6, 6);
          }
          if (__cond_1) {
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(3));
          }
          if (__cond_4) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 61440), 0, 0, 4, 12, 4, 4);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
          asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(6));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
          if (__cond_4) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 43008), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), 96, 192, 64, 0, 1, 0, (bool)1);
          }
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
          asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(2));
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (__cond_4) {
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 36864), 0, 0, 6, 8, 6, 6);
          }
          if (__cond_1) {
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2));
          }
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
          if (__cond_4) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 102400), 0, 0, 4, 8, 4, 4);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
          if (__cond_1) {
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(3));
          }
          asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(4));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
          if (__cond_4) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 49152), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), 96, 128, 64, 0, 1, 0, (bool)1);
          }
          asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(1));
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (__cond_1) {
            asc_sync_intra_wait(PIPE_FIX, 21);
            asc_sync_intra_wait(PIPE_FIX, 5);
          }
          asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(2));
          if (__cond_4) {
            asc_set_l0c_copy_nz_para(1, 0, 0);
            asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[26112])), ((__cc__ float*)buf_dyn_l0c + 43008), 64, 96, 64, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
          }
          asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(5));
          asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(1));
          if (__cond_4) {
            asc_set_l0c_copy_nz_para(1, 0, 0);
            asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[29184])), ((__cc__ float*)buf_dyn_l0c + 49152), 64, 96, 64, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
          }
          asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(4));
          if (__cond_1) {
            asc_sync_intra_arrive(PIPE_FIX, 8);
            asc_sync_intra_arrive(PIPE_FIX, 24);
          }
          asc_sync_intra_wait(PIPE_MTE1, 28);
          asc_sync_intra_wait(PIPE_MTE1, 12);
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (__cond_4) {
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 135168), 0, 0, 6, 4, 6, 6);
          }
          asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(4));
          if (__cond_4) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 94208), 0, 0, 8, 4, 8, 8);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          if (__cond_4) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 30720), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 128, 0, 1, 0, (((i * 3) + max(0, (((n0 + len_q) - len_kv) >> 6))) == max(0, (((n0 + len_q) - len_kv) >> 6))));
          }
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          asc_sync_intra_wait(PIPE_MTE1, 27);
          asc_sync_intra_wait(PIPE_MTE1, 11);
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (__cond_4) {
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 141312), 0, 0, 6, 4, 6, 6);
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 49152), 0, 0, 4, 12, 4, 12);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          if (__cond_4) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 192, 0, 1, 0, (((i * 3) + max(0, (((n0 + len_q) - len_kv) >> 6))) == max(0, (((n0 + len_q) - len_kv) >> 6))));
          }
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (__cond_4) {
            asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 141312), 0, 0, 6, 4, 6, 4);
          }
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (__cond_4) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432), 0, 0, 12, 6, 12, 12);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(3));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          if (__cond_4) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 18432), ((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cb__ bfloat16_t*)buf_dyn_l0b), 64, 96, 192, 0, 1, 0, (bool)1);
          }
          asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
          if (__cond_4) {
            asc_set_atomic_add_float();
          }
          asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
          if (__cond_4) {
            if (0 < (((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192))) {
              asc_set_l0c_copy_nz_para(1, 0, 0);
              asc_copy_l0c2gm((&(dq_acc[((((((int64_t)i) * (int64_t)147456) + (max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6)) * (int64_t)49152)) + (((int64_t)q_start) * (int64_t)768)) + (((int64_t)h) * (int64_t)192))])), ((__cc__ float*)buf_dyn_l0c + 18432), 192, min(64, max((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)), 0)), 768, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
            }
          }
          asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(3));
          if (__cond_4) {
            asc_set_atomic_none();
          }
          bool __cond_5 = ((((i * 3) + max(0, (((n0 + len_q) - len_kv) >> 6))) + 2) < ((len_q + 63) >> 6));
          asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(4));
          if (__cond_5) {
            if (128 < (((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192))) {
              asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
              asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 73728), (&(q[(((((((int64_t)i) * (int64_t)147456) + (max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6)) * (int64_t)49152)) + (((int64_t)q_start) * (int64_t)768)) + (((int64_t)h) * (int64_t)192)) + (int64_t)98304)])), 1536, static_cast<asc_load_l2_cache_mode>(0), min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 128), 0)), 192, 0, 0);
            }
            asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 73728) + (min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 128), 0)) * 32)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>(12), .blk_num = static_cast<uint64_t>(max(0, (64 - max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 128), 0)))), .dst_gap = static_cast<uint64_t>((64 - max(0, (64 - max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 128), 0)))))});
          }
          asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(1));
          if (__cond_2) {
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
          }
          if (__cond_5) {
            if (128 < (((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192))) {
              asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
              asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 118784), (&(dout[(((((((int64_t)i) * (int64_t)98304) + (max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6)) * (int64_t)32768)) + (((int64_t)q_start) * (int64_t)512)) + (((int64_t)h) * (int64_t)128)) + (int64_t)65536)])), 1024, static_cast<asc_load_l2_cache_mode>(0), min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 128), 0)), 128, 0, 0);
            }
            asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 118784) + (min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 128), 0)) * 32)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>(8), .blk_num = static_cast<uint64_t>(max(0, (64 - max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 128), 0)))), .dst_gap = static_cast<uint64_t>((64 - max(0, (64 - max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 128), 0)))))});
          }
          if (__cond_2) {
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
          }
          if (__cond_5) {
            if (128 < (((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192))) {
              asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
              asc_copy_gm2l1_dn2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 126976), (&(dout[(((((((int64_t)i) * (int64_t)98304) + (max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6)) * (int64_t)32768)) + (((int64_t)q_start) * (int64_t)512)) + (((int64_t)h) * (int64_t)128)) + (int64_t)65536)])), 1024, static_cast<asc_load_l2_cache_mode>(0), 128, min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 128), 0)), 0, 0);
            }
            asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 126976) + (((min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 128), 0)) + 15) >> 4) * 4096)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>((4 - ((min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 128), 0)) + 15) >> 4))), .blk_num = static_cast<uint64_t>(128), .dst_gap = static_cast<uint64_t>(0)});
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1), 0, 0, 6, 12, 6, 6);
          }
          asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(1));
          if (__cond_5) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 73728), 0, 0, 4, 12, 4, 4);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
          asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(5));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
          if (__cond_5) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 43008), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), 96, 192, 64, 0, 1, 0, (bool)1);
          }
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
          asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(2));
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (__cond_5) {
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 36864), 0, 0, 6, 8, 6, 6);
          }
          if (__cond_2) {
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
          }
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
          if (__cond_5) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 118784), 0, 0, 4, 8, 4, 4);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
          if (__cond_2) {
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
          }
          asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(4));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
          if (__cond_5) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 49152), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), 96, 128, 64, 0, 1, 0, (bool)1);
          }
          asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(1));
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(2));
          if (__cond_5) {
            asc_set_l0c_copy_nz_para(1, 0, 0);
            asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[19968])), ((__cc__ float*)buf_dyn_l0c + 43008), 64, 96, 64, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
          }
          asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(2));
          asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(1));
          if (__cond_5) {
            asc_set_l0c_copy_nz_para(1, 0, 0);
            asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[23040])), ((__cc__ float*)buf_dyn_l0c + 49152), 64, 96, 64, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
          }
          asc_sync_intra_arrive(PIPE_FIX, 4);
          asc_sync_intra_arrive(PIPE_FIX, 20);
          asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(1));
          if (__cond_1) {
            asc_sync_intra_wait(PIPE_MTE1, 23);
            asc_sync_intra_wait(PIPE_MTE1, 7);
          }
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (__cond_5) {
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 147456), 0, 0, 6, 4, 6, 6);
          }
          if (__cond_1) {
            asc_sync_intra_arrive(PIPE_MTE1, 1);
            asc_sync_intra_arrive(PIPE_MTE1, 17);
          }
          if (__cond_5) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 110592), 0, 0, 8, 4, 8, 8);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          if (__cond_5) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 30720), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 128, 0, 1, 0, (bool)0);
          }
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (__cond_1) {
            asc_sync_intra_wait(PIPE_MTE1, 22);
            asc_sync_intra_wait(PIPE_MTE1, 6);
          }
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (__cond_5) {
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 153600), 0, 0, 6, 4, 6, 6);
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 61440), 0, 0, 4, 12, 4, 12);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          if (__cond_1) {
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
          }
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          if (__cond_5) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 192, 0, 1, 0, (bool)0);
          }
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (__cond_5) {
            asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 153600), 0, 0, 6, 4, 6, 4);
          }
          if (__cond_1) {
            asc_sync_intra_arrive(PIPE_MTE1, 0);
            asc_sync_intra_arrive(PIPE_MTE1, 16);
          }
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
          if (__cond_5) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432), 0, 0, 12, 6, 12, 12);
          }
          asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(3));
          asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
          if (__cond_5) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 18432), ((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cb__ bfloat16_t*)buf_dyn_l0b), 64, 96, 192, 0, 1, 0, (bool)1);
          }
          asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
          if (__cond_5) {
            asc_set_atomic_add_float();
          }
          asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
          if (__cond_5) {
            if (64 < (((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192))) {
              asc_set_l0c_copy_nz_para(1, 0, 0);
              asc_copy_l0c2gm((&(dq_acc[(((((((int64_t)i) * (int64_t)147456) + (max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6)) * (int64_t)49152)) + (((int64_t)q_start) * (int64_t)768)) + (((int64_t)h) * (int64_t)192)) + (int64_t)49152)])), ((__cc__ float*)buf_dyn_l0c + 18432), 192, min(64, max(((((total_q - q_start) - (max(0, (((n0 + len_q) - len_kv) >> 6)) * 64)) - (i * 192)) - 64), 0)), 768, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
            }
          }
          asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(0));
          if (__cond_5) {
            asc_set_atomic_none();
          }
        }
      }
    }
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7));
    asc_lock(PIPE_M, 4, ASC_LOCK_NON_BLOCK);
    asc_unlock(PIPE_M, 4, ASC_LOCK_NON_BLOCK);
    asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(7));
    int8_t __cond_7 = ((int8_t)(bool)0);
    if (h < 4) {
      if ((bool)__cond_9) {
        __cond_7 = ((int8_t)((max((((len_q + 63) >> 6) - max(0, (((n0 + len_q) - len_kv) >> 6))), 1) % 3) == 1));
      }
    }
    asc_sync_intra_wait(PIPE_MTE1, 31);
    asc_sync_intra_wait(PIPE_MTE1, 15);
    asc_lock(PIPE_MTE1, 4, ASC_LOCK_BLOCK);
    asc_unlock(PIPE_MTE1, 4, ASC_LOCK_BLOCK);
    asc_sync_pipe(PIPE_MTE1);
    if (h < 4) {
      if ((bool)__cond_9) {
        if ((bool)__cond_7) {
          asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 135168), 0, 0, 6, 4, 6, 6);
        }
      }
    }
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7));
    if (h < 4) {
      if ((bool)__cond_9) {
        if ((bool)__cond_7) {
          asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 94208), 0, 0, 8, 4, 8, 8);
        }
      }
    }
    asc_lock(PIPE_MTE1, 3, ASC_LOCK_NON_BLOCK);
    asc_unlock(PIPE_MTE1, 3, ASC_LOCK_NON_BLOCK);
    asc_lock(PIPE_M, 3, ASC_LOCK_BLOCK);
    asc_unlock(PIPE_M, 3, ASC_LOCK_BLOCK);
    if (h < 4) {
      if ((bool)__cond_9) {
        if ((bool)__cond_7) {
          asc_mmad(((__cc__ float*)buf_dyn_l0c + 30720), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 128, 0, 1, 0, (max((((len_q + 63) >> 6) - 1), max(0, (((n0 + len_q) - len_kv) >> 6))) == max(0, (((n0 + len_q) - len_kv) >> 6))));
        }
      }
    }
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(7));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(7));
    if (h < 4) {
      if ((bool)__cond_9) {
        if ((bool)__cond_7) {
          asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 141312), 0, 0, 6, 4, 6, 6);
        }
      }
      if ((bool)__cond_9) {
        if ((bool)__cond_7) {
          asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 49152), 0, 0, 4, 12, 4, 12);
        }
      }
    }
    asc_lock(PIPE_MTE1, 2, ASC_LOCK_NON_BLOCK);
    asc_unlock(PIPE_MTE1, 2, ASC_LOCK_NON_BLOCK);
    asc_lock(PIPE_M, 2, ASC_LOCK_BLOCK);
    asc_unlock(PIPE_M, 2, ASC_LOCK_BLOCK);
    if (h < 4) {
      if ((bool)__cond_9) {
        if ((bool)__cond_7) {
          asc_mmad(((__cc__ float*)buf_dyn_l0c), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 192, 0, 1, 0, (max((((len_q + 63) >> 6) - 1), max(0, (((n0 + len_q) - len_kv) >> 6))) == max(0, (((n0 + len_q) - len_kv) >> 6))));
        }
      }
    }
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(6));
    if (h < 4) {
      if ((bool)__cond_9) {
        if ((bool)__cond_7) {
          asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 141312), 0, 0, 6, 4, 6, 4);
        }
      }
    }
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(6));
    if (h < 4) {
      if ((bool)__cond_9) {
        if ((bool)__cond_7) {
          asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432), 0, 0, 12, 6, 12, 12);
        }
      }
    }
    asc_lock(PIPE_MTE1, 1, ASC_LOCK_NON_BLOCK);
    asc_unlock(PIPE_MTE1, 1, ASC_LOCK_NON_BLOCK);
    asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(7));
    asc_lock(PIPE_M, 1, ASC_LOCK_BLOCK);
    asc_unlock(PIPE_M, 1, ASC_LOCK_BLOCK);
    if (h < 4) {
      if ((bool)__cond_9) {
        if ((bool)__cond_7) {
          asc_mmad(((__cc__ float*)buf_dyn_l0c + 18432), ((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cb__ bfloat16_t*)buf_dyn_l0b), 64, 96, 192, 0, 1, 0, (bool)1);
        }
      }
    }
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(7));
    if (h < 4) {
      if ((bool)__cond_9) {
        if ((bool)__cond_7) {
          asc_set_atomic_add_float();
        }
      }
    }
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(7));
    if (h < 4) {
      if ((bool)__cond_9) {
        if ((bool)__cond_7) {
          if (0 < ((total_q - q_start) - (max((((len_q + 63) >> 6) - 1), max(0, (((n0 + len_q) - len_kv) >> 6))) * 64))) {
            asc_set_l0c_copy_nz_para(1, 0, 0);
            asc_copy_l0c2gm((&(dq_acc[(((max((((((int64_t)len_q) + (int64_t)63) >> (int64_t)6) - (int64_t)1), max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6))) * (int64_t)49152) + (((int64_t)q_start) * (int64_t)768)) + (((int64_t)h) * (int64_t)192))])), ((__cc__ float*)buf_dyn_l0c + 18432), 192, min(64, max(((total_q - q_start) - (max((((len_q + 63) >> 6) - 1), max(0, (((n0 + len_q) - len_kv) >> 6))) * 64)), 0)), 768, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
          }
        }
      }
      if ((bool)__cond_9) {
        if ((bool)__cond_7) {
          asc_set_atomic_none();
        }
      }
    }
    int8_t __cond_6 = ((int8_t)(bool)0);
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          __cond_6 = ((int8_t)((max((((len_q + 63) >> 6) - max(0, (((n0 + len_q) - len_kv) >> 6))), 1) % 3) == 2));
        }
      }
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if ((bool)__cond_6) {
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 147456), 0, 0, 6, 4, 6, 6);
          }
        }
      }
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if ((bool)__cond_6) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 110592), 0, 0, 8, 4, 8, 8);
          }
        }
      }
    }
    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(7));
    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(7));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if ((bool)__cond_6) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 30720), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 128, 0, 1, 0, (max((((len_q + 63) >> 6) - 1), max(0, (((n0 + len_q) - len_kv) >> 6))) == max(0, (((n0 + len_q) - len_kv) >> 6))));
          }
        }
      }
    }
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(5));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(5));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if ((bool)__cond_6) {
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 153600), 0, 0, 6, 4, 6, 6);
          }
        }
      }
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if ((bool)__cond_6) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 61440), 0, 0, 4, 12, 4, 12);
          }
        }
      }
    }
    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(6));
    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(6));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if ((bool)__cond_6) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 192, 0, 1, 0, (max((((len_q + 63) >> 6) - 1), max(0, (((n0 + len_q) - len_kv) >> 6))) == max(0, (((n0 + len_q) - len_kv) >> 6))));
          }
        }
      }
    }
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if ((bool)__cond_6) {
            asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 153600), 0, 0, 6, 4, 6, 4);
          }
        }
      }
    }
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if ((bool)__cond_6) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432), 0, 0, 12, 6, 12, 12);
          }
        }
      }
    }
    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(5));
    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(5));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if ((bool)__cond_6) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 18432), ((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cb__ bfloat16_t*)buf_dyn_l0b), 64, 96, 192, 0, 1, 0, (bool)1);
          }
        }
      }
    }
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(6));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if ((bool)__cond_6) {
            asc_set_atomic_add_float();
          }
        }
      }
    }
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(6));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if ((bool)__cond_6) {
            if (0 < ((total_q - q_start) - (max((((len_q + 63) >> 6) - 1), max(0, (((n0 + len_q) - len_kv) >> 6))) * 64))) {
              asc_set_l0c_copy_nz_para(1, 0, 0);
              asc_copy_l0c2gm((&(dq_acc[(((max((((((int64_t)len_q) + (int64_t)63) >> (int64_t)6) - (int64_t)1), max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6))) * (int64_t)49152) + (((int64_t)q_start) * (int64_t)768)) + (((int64_t)h) * (int64_t)192))])), ((__cc__ float*)buf_dyn_l0c + 18432), 192, min(64, max(((total_q - q_start) - (max((((len_q + 63) >> 6) - 1), max(0, (((n0 + len_q) - len_kv) >> 6))) * 64)), 0)), 768, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
            }
          }
        }
      }
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if ((bool)__cond_6) {
            asc_set_atomic_none();
          }
        }
      }
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if (!((bool)__cond_6)) {
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 159744), 0, 0, 6, 4, 6, 6);
          }
        }
      }
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if (!((bool)__cond_6)) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 126976), 0, 0, 8, 4, 8, 8);
          }
        }
      }
    }
    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(4));
    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(4));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if (!((bool)__cond_6)) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 30720), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 128, 0, 1, 0, (max((((len_q + 63) >> 6) - 1), max(0, (((n0 + len_q) - len_kv) >> 6))) == max(0, (((n0 + len_q) - len_kv) >> 6))));
          }
        }
      }
    }
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if (!((bool)__cond_6)) {
            asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 165888), 0, 0, 6, 4, 6, 6);
          }
        }
      }
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if (!((bool)__cond_6)) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 73728), 0, 0, 4, 12, 4, 12);
          }
        }
      }
    }
    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(3));
    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(3));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if (!((bool)__cond_6)) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 192, 0, 1, 0, (max((((len_q + 63) >> 6) - 1), max(0, (((n0 + len_q) - len_kv) >> 6))) == max(0, (((n0 + len_q) - len_kv) >> 6))));
          }
        }
      }
    }
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if (!((bool)__cond_6)) {
            asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 165888), 0, 0, 6, 4, 6, 4);
          }
        }
      }
    }
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if (!((bool)__cond_6)) {
            asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432), 0, 0, 12, 6, 12, 12);
          }
        }
      }
    }
    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(2));
    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(2));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if (!((bool)__cond_6)) {
            asc_mmad(((__cc__ float*)buf_dyn_l0c + 18432), ((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cb__ bfloat16_t*)buf_dyn_l0b), 64, 96, 192, 0, 1, 0, (bool)1);
          }
        }
      }
    }
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(5));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if (!((bool)__cond_6)) {
            asc_set_atomic_add_float();
          }
        }
      }
    }
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(5));
    if (h < 4) {
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if (!((bool)__cond_6)) {
            if (0 < ((total_q - q_start) - (max((((len_q + 63) >> 6) - 1), max(0, (((n0 + len_q) - len_kv) >> 6))) * 64))) {
              asc_set_l0c_copy_nz_para(1, 0, 0);
              asc_copy_l0c2gm((&(dq_acc[(((max((((((int64_t)len_q) + (int64_t)63) >> (int64_t)6) - (int64_t)1), max((int64_t)0, (((((int64_t)n0) + ((int64_t)len_q)) - ((int64_t)len_kv)) >> (int64_t)6))) * (int64_t)49152) + (((int64_t)q_start) * (int64_t)768)) + (((int64_t)h) * (int64_t)192))])), ((__cc__ float*)buf_dyn_l0c + 18432), 192, min(64, max(((total_q - q_start) - (max((((len_q + 63) >> 6) - 1), max(0, (((n0 + len_q) - len_kv) >> 6))) * 64)), 0)), 768, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
            }
          }
        }
      }
      if ((bool)__cond_9) {
        if (!((bool)__cond_7)) {
          if (!((bool)__cond_6)) {
            asc_set_atomic_none();
          }
        }
      }
      if ((bool)__cond_9) {
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[0])), ((__cc__ float*)buf_dyn_l0c), 192, 96, 192, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
      }
      if ((bool)__cond_9) {
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[9216])), ((__cc__ float*)buf_dyn_l0c + 30720), 128, 96, 128, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
      }
    }
    asc_sync_intra_arrive(PIPE_FIX, 14);
    asc_sync_intra_arrive(PIPE_FIX, 30);
    asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_intra_wait(PIPE_MTE1, 2);
    asc_sync_intra_wait(PIPE_MTE1, 18);
    asc_sync_intra_wait(PIPE_MTE1, 3);
    asc_sync_intra_wait(PIPE_MTE1, 19);
    asc_sync_intra_wait(PIPE_FIX, 4);
    asc_sync_intra_wait(PIPE_FIX, 20);
    asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(1));
    asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(2));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_intra_wait(PIPE_FIX, 5);
    asc_sync_intra_wait(PIPE_FIX, 21);
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(3));
  }
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    asc_sync_intra_arrive(PIPE_MTE3, 2);
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
    asc_sync_intra_arrive(PIPE_MTE3, 3);
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
    asc_sync_intra_arrive(PIPE_V, 4);
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_intra_arrive(PIPE_V, 5);
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
    int32_t h_1 = (h_off[0] + (((int32_t)block_idx) & 1));
    int64_t sid_1 = asc_get_sub_block_id();
    if (h_1 < 4) {
      cnt[0] = 0;
      req[0] = 0;
      n0_l[0] = 0;
      for (int32_t g_1 = 0; g_1 < 3; ++g_1) {
        int32_t nt_1 = ((((cu_kv[(g_1 + 1)] + 95) - cu_kv[g_1]) / 96) + ((((cu_kv[(g_1 + 1)] + 95) - cu_kv[g_1]) % 96) >> 31));
        bool __cond_0_1 = ((cnt[0] <= (((int32_t)block_idx) >> 1)) & ((((int32_t)block_idx) >> 1) < (cnt[0] + nt_1)));
        if (__cond_0_1) {
          req[0] = g_1;
          n0_l[0] = (((((int32_t)block_idx) >> 1) * 96) - (cnt[0] * 96));
        }
        cnt[0] = (cnt[0] + nt_1);
      }
      int32_t condval_5;
      if (((((int32_t)block_idx) >> 1) < cnt[0])) {
        condval_5 = 1;
      } else {
        condval_5 = 0;
      }
      live[0] = condval_5;
    }
    int8_t __cond_9_1 = ((int8_t)(bool)0);
    if (h_1 < 4) {
      __cond_9_1 = ((int8_t)(live[0] == 1));
    }
    int32_t n0_1 = 0;
    if (h_1 < 4) {
      if ((bool)__cond_9_1) {
        n0_1 = n0_l[0];
      }
    }
    int32_t q_start_1 = 0;
    if (h_1 < 4) {
      if ((bool)__cond_9_1) {
        int32_t condval_6;
        if (((0 <= req[0]) && (req[0] < 4))) {
          condval_6 = cu_q[req[(int64_t)0]];
        } else {
          condval_6 = 0;
        }
        q_start_1 = condval_6;
      }
    }
    int32_t kv_start_1 = 0;
    if (h_1 < 4) {
      if ((bool)__cond_9_1) {
        int32_t condval_7;
        if (((0 <= req[0]) && (req[0] < 4))) {
          condval_7 = cu_kv[req[(int64_t)0]];
        } else {
          condval_7 = 0;
        }
        kv_start_1 = condval_7;
      }
    }
    int32_t len_q_1 = 0;
    if (h_1 < 4) {
      if ((bool)__cond_9_1) {
        int32_t condval_8;
        if (((-1 <= req[0]) && (req[0] < 3))) {
          condval_8 = cu_q[(((int64_t)req[(int64_t)0]) + (int64_t)1)];
        } else {
          condval_8 = 0;
        }
        len_q_1 = (condval_8 - q_start_1);
      }
    }
    int32_t len_kv_1 = 0;
    if (h_1 < 4) {
      if ((bool)__cond_9_1) {
        int32_t condval_9;
        if (((-1 <= req[0]) && (req[0] < 3))) {
          condval_9 = cu_kv[(((int64_t)req[(int64_t)0]) + (int64_t)1)];
        } else {
          condval_9 = 0;
        }
        len_kv_1 = (condval_9 - kv_start_1);
      }
      if ((bool)__cond_9_1) {
        for (int32_t i_1 = 0; i_1 < ((max((((len_q_1 + 63) >> 6) - max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6))), 1) + 2) / 3); ++i_1) {
          asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
          if (0 < (((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192))) {
            asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[47808]))), (__gm__ uint8_t*)((&(lse[((((((int64_t)i_1) * (int64_t)192) + (max((int64_t)0, (((((int64_t)n0_1) + ((int64_t)len_q_1)) - ((int64_t)len_kv_1)) >> (int64_t)6)) * (int64_t)64)) + (((int64_t)h_1) * ((int64_t)total_q))) + ((int64_t)q_start_1))]))), 1, (min(64, max((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)), 0)) * 4), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (min(64, max((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)), 0)) * 4), (min(64, max((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)), 0)) * 4));
          }
          if (0 < (((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192))) {
            asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[47872]))), (__gm__ uint8_t*)((&(delta[((((((int64_t)i_1) * (int64_t)192) + (max((int64_t)0, (((((int64_t)n0_1) + ((int64_t)len_q_1)) - ((int64_t)len_kv_1)) >> (int64_t)6)) * (int64_t)64)) + (((int64_t)h_1) * ((int64_t)total_q))) + ((int64_t)q_start_1))]))), 1, (min(64, max((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)), 0)) * 4), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (min(64, max((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)), 0)) * 4), (min(64, max((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)), 0)) * 4));
          }
          asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
          bool __cond_1_1 = ((((i_1 * 3) + max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6))) + 1) < ((len_q_1 + 63) >> 6));
          if (__cond_1_1) {
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
            if (64 < (((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192))) {
              asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[47936]))), (__gm__ uint8_t*)((&(lse[(((((((int64_t)i_1) * (int64_t)192) + (max((int64_t)0, (((((int64_t)n0_1) + ((int64_t)len_q_1)) - ((int64_t)len_kv_1)) >> (int64_t)6)) * (int64_t)64)) + (((int64_t)h_1) * ((int64_t)total_q))) + ((int64_t)q_start_1)) + (int64_t)64)]))), 1, (min(64, max(((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)) - 64), 0)) * 4), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (min(64, max(((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)) - 64), 0)) * 4), (min(64, max(((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)) - 64), 0)) * 4));
            }
            if (64 < (((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192))) {
              asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[48000]))), (__gm__ uint8_t*)((&(delta[(((((((int64_t)i_1) * (int64_t)192) + (max((int64_t)0, (((((int64_t)n0_1) + ((int64_t)len_q_1)) - ((int64_t)len_kv_1)) >> (int64_t)6)) * (int64_t)64)) + (((int64_t)h_1) * ((int64_t)total_q))) + ((int64_t)q_start_1)) + (int64_t)64)]))), 1, (min(64, max(((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)) - 64), 0)) * 4), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (min(64, max(((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)) - 64), 0)) * 4), (min(64, max(((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)) - 64), 0)) * 4));
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
          }
          bool __cond_2_1 = ((((i_1 * 3) + max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6))) + 2) < ((len_q_1 + 63) >> 6));
          if (__cond_2_1) {
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
            if (128 < (((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192))) {
              asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[48064]))), (__gm__ uint8_t*)((&(lse[(((((((int64_t)i_1) * (int64_t)192) + (max((int64_t)0, (((((int64_t)n0_1) + ((int64_t)len_q_1)) - ((int64_t)len_kv_1)) >> (int64_t)6)) * (int64_t)64)) + (((int64_t)h_1) * ((int64_t)total_q))) + ((int64_t)q_start_1)) + (int64_t)128)]))), 1, (min(64, max(((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)) - 128), 0)) * 4), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (min(64, max(((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)) - 128), 0)) * 4), (min(64, max(((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)) - 128), 0)) * 4));
            }
            if (128 < (((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192))) {
              asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[48128]))), (__gm__ uint8_t*)((&(delta[(((((((int64_t)i_1) * (int64_t)192) + (max((int64_t)0, (((((int64_t)n0_1) + ((int64_t)len_q_1)) - ((int64_t)len_kv_1)) >> (int64_t)6)) * (int64_t)64)) + (((int64_t)h_1) * ((int64_t)total_q))) + ((int64_t)q_start_1)) + (int64_t)128)]))), 1, (min(64, max(((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)) - 128), 0)) * 4), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (min(64, max(((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)) - 128), 0)) * 4), (min(64, max(((((total_q - q_start_1) - (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) - (i_1 * 192)) - 128), 0)) * 4));
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
          }
          bool fast = (((n0_1 + 96) <= len_kv_1) & ((((i_1 * 192) + (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) + 64) <= len_q_1));
          bool fast_1 = (fast & ((n0_1 + 95) <= ((((i_1 * 192) + (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) + len_kv_1) - len_q_1)));
          asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
          asc_sync_intra_wait(PIPE_V, 13);
          if (fast_1) {
            _bwd_main_kernel_simd_vf_0(buf_dyn_shmem);
          }
          if (!fast_1) {
            asc_vf_call<_bwd_main_kernel_simt_vf_0>(cce::dim3(128), sid_1, n0_1, len_kv_1, i_1, len_q_1, buf_dyn_shmem);
          }
          asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
          ascend_nd2nz_scatter<48, 64, bfloat16_t, bfloat16_t>((__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[89472]))), (__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[70656]))));
          asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
          asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
          asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((sid * 768) + 135168))), (__ubuf__ void*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[70656]))), 4, 48, 1, 48);
          asc_sync_intra_arrive(PIPE_MTE3, 12);
          ascend_nd2nz_scatter<48, 64, bfloat16_t, bfloat16_t>((__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[92544]))), (__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[73792]))));
          asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
          asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
          asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((sid * 768) + 141312))), (__ubuf__ void*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[73792]))), 4, 48, 1, 48);
          asc_sync_intra_arrive(PIPE_MTE3, 11);
          if (0 < i_1) {
            asc_set_atomic_add_float();
            asc_set_atomic_none();
          }
          bool __cond_4_1 = ((((i_1 * 3) + max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6))) + 1) < ((len_q_1 + 63) >> 6));
          int8_t fast_2 = ((int8_t)(bool)0);
          if (__cond_4_1) {
            fast_2 = ((int8_t)(((n0_1 + 96) <= len_kv_1) & ((((i_1 * 192) + (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) + 128) <= len_q_1)));
          }
          int8_t fast_3 = ((int8_t)(bool)0);
          if (__cond_4_1) {
            fast_3 = ((int8_t)(((bool)fast_2) & ((n0_1 + 31) <= ((((i_1 * 192) + (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) + len_kv_1) - len_q_1))));
          }
          if (__cond_1_1) {
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
            asc_sync_intra_wait(PIPE_V, 8);
          }
          if (__cond_4_1) {
            if ((bool)fast_3) {
              _bwd_main_kernel_simd_vf_1(buf_dyn_shmem);
            }
            if (!((bool)fast_3)) {
              asc_vf_call<_bwd_main_kernel_simt_vf_1>(cce::dim3(128), sid_1, n0_1, len_kv_1, i_1, len_q_1, buf_dyn_shmem);
            }
          }
          if (__cond_1_1) {
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
            asc_sync_intra_arrive(PIPE_V, 5);
            asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
          }
          if (__cond_4_1) {
            ascend_nd2nz_scatter<48, 64, bfloat16_t, bfloat16_t>((__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[89472]))), (__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[76928]))));
          }
          if (__cond_1_1) {
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(3));
            asc_sync_intra_wait(PIPE_MTE3, 1);
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(3));
          }
          if (__cond_4_1) {
            asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((sid * 768) + 147456))), (__ubuf__ void*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[76928]))), 4, 48, 1, 48);
          }
          if (__cond_1_1) {
            asc_sync_intra_arrive(PIPE_MTE3, 7);
            asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
            asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
          }
          if (__cond_4_1) {
            ascend_nd2nz_scatter<48, 64, bfloat16_t, bfloat16_t>((__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[92544]))), (__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[80064]))));
          }
          if (__cond_1_1) {
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
            asc_sync_intra_wait(PIPE_MTE3, 0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
          }
          if (__cond_4_1) {
            asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((sid * 768) + 153600))), (__ubuf__ void*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[80064]))), 4, 48, 1, 48);
          }
          if (__cond_1_1) {
            asc_sync_intra_arrive(PIPE_MTE3, 6);
            asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
          }
          if (__cond_4_1) {
            asc_set_atomic_add_float();
            asc_set_atomic_none();
          }
          bool __cond_5_1 = ((((i_1 * 3) + max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6))) + 2) < ((len_q_1 + 63) >> 6));
          int8_t fast_4 = ((int8_t)(bool)0);
          if (__cond_5_1) {
            fast_4 = ((int8_t)(((n0_1 + 96) <= len_kv_1) & ((((i_1 * 192) + (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) + 192) <= len_q_1)));
          }
          int8_t fast_5 = ((int8_t)(bool)0);
          if (__cond_5_1) {
            fast_5 = ((int8_t)(((bool)fast_4) & (n0_1 <= (((((i_1 * 192) + (max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6)) * 64)) + len_kv_1) + 33) - len_q_1))));
          }
          if (__cond_2_1) {
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
          }
          asc_sync_intra_wait(PIPE_V, 4);
          if (__cond_5_1) {
            if ((bool)fast_5) {
              _bwd_main_kernel_simd_vf_2(buf_dyn_shmem);
            }
            if (!((bool)fast_5)) {
              asc_vf_call<_bwd_main_kernel_simt_vf_2>(cce::dim3(128), sid_1, n0_1, len_kv_1, i_1, len_q_1, buf_dyn_shmem);
            }
          }
          asc_sync_intra_arrive(PIPE_V, 4);
          if (__cond_2_1) {
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
            asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
          }
          if (__cond_5_1) {
            ascend_nd2nz_scatter<48, 64, bfloat16_t, bfloat16_t>((__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[89472]))), (__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[83200]))));
          }
          if (__cond_2_1) {
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
          }
          asc_sync_intra_wait(PIPE_MTE3, 10);
          if (__cond_2_1) {
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
          }
          if (__cond_5_1) {
            asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((sid * 768) + 159744))), (__ubuf__ void*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[83200]))), 4, 48, 1, 48);
          }
          asc_sync_intra_arrive(PIPE_MTE3, 3);
          if (__cond_2_1) {
            asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
            asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
          }
          if (__cond_5_1) {
            ascend_nd2nz_scatter<48, 64, bfloat16_t, bfloat16_t>((__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[92544]))), (__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[86336]))));
          }
          if (__cond_2_1) {
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
          }
          asc_sync_intra_wait(PIPE_MTE3, 9);
          if (__cond_2_1) {
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
          }
          if (__cond_5_1) {
            asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((sid * 768) + 165888))), (__ubuf__ void*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[86336]))), 4, 48, 1, 48);
          }
          asc_sync_intra_arrive(PIPE_MTE3, 2);
          if (__cond_2_1) {
            asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
          }
          if (__cond_5_1) {
            asc_set_atomic_add_float();
            asc_set_atomic_none();
          }
        }
      }
    }
    asc_sync_intra_arrive(PIPE_MTE3, 15);
    int8_t __cond_7_1 = ((int8_t)(bool)0);
    if (h_1 < 4) {
      if ((bool)__cond_9_1) {
        __cond_7_1 = ((int8_t)((max((((len_q_1 + 63) >> 6) - max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6))), 1) % 3) == 1));
      }
      if ((bool)__cond_9_1) {
        if ((bool)__cond_7_1) {
          asc_set_atomic_add_float();
        }
      }
      if ((bool)__cond_9_1) {
        if ((bool)__cond_7_1) {
          asc_set_atomic_none();
        }
      }
    }
    int8_t __cond_6_1 = ((int8_t)(bool)0);
    if (h_1 < 4) {
      if ((bool)__cond_9_1) {
        if (!((bool)__cond_7_1)) {
          __cond_6_1 = ((int8_t)((max((((len_q_1 + 63) >> 6) - max(0, (((n0_1 + len_q_1) - len_kv_1) >> 6))), 1) % 3) == 2));
        }
      }
      if ((bool)__cond_9_1) {
        if (!((bool)__cond_7_1)) {
          if ((bool)__cond_6_1) {
            asc_set_atomic_add_float();
          }
        }
      }
      if ((bool)__cond_9_1) {
        if (!((bool)__cond_7_1)) {
          if ((bool)__cond_6_1) {
            asc_set_atomic_none();
          }
        }
      }
      if ((bool)__cond_9_1) {
        if (!((bool)__cond_7_1)) {
          if (!((bool)__cond_6_1)) {
            asc_set_atomic_add_float();
          }
        }
      }
      if ((bool)__cond_9_1) {
        if (!((bool)__cond_7_1)) {
          if (!((bool)__cond_6_1)) {
            asc_set_atomic_none();
          }
        }
      }
    }
    asc_sync_intra_wait(PIPE_V, 14);
    if (h_1 < 4) {
      if ((bool)__cond_9_1) {
        asc_vf_call<_bwd_main_kernel_simt_vf_3>(cce::dim3(128), buf_dyn_shmem);
      }
    }
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(6));
    int8_t __cond_8 = ((int8_t)(bool)0);
    if (h_1 < 4) {
      if ((bool)__cond_9_1) {
        __cond_8 = ((int8_t)(((((((int32_t)sid_1) * 48) + kv_start_1) + n0_1) + 48) <= (kv_start_1 + len_kv_1)));
      }
    }
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(6));
    if (h_1 < 4) {
      if ((bool)__cond_9_1) {
        if ((bool)__cond_8) {
          if (0 < (((total_kv - kv_start_1) - n0_1) - (((int32_t)sid_1) * 48))) {
            asc_copy_ub2gm_align((__gm__ uint8_t*)((&(dk[((((sid_1 * (int64_t)36864) + (((int64_t)kv_start_1) * (int64_t)768)) + (((int64_t)n0_1) * (int64_t)768)) + (((int64_t)h_1) * (int64_t)192))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[30720]))), min(48, max((((total_kv - kv_start_1) - n0_1) - (((int32_t)sid_1) * 48)), 0)), 384, static_cast<asc_store_l2_cache_mode>(4), 1536, 384);
          }
        }
      }
      if ((bool)__cond_9_1) {
        if ((bool)__cond_8) {
          if (0 < (((total_kv - kv_start_1) - n0_1) - (((int32_t)sid_1) * 48))) {
            asc_copy_ub2gm_align((__gm__ uint8_t*)((&(dv[((((sid_1 * (int64_t)24576) + (((int64_t)kv_start_1) * (int64_t)512)) + (((int64_t)n0_1) * (int64_t)512)) + (((int64_t)h_1) * (int64_t)128))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[64512]))), min(48, max((((total_kv - kv_start_1) - n0_1) - (((int32_t)sid_1) * 48)), 0)), 256, static_cast<asc_store_l2_cache_mode>(4), 1024, 256);
          }
        }
      }
      if ((bool)__cond_9_1) {
        if (!((bool)__cond_8)) {
          asc_vf_call<_bwd_main_kernel_simt_vf_4>(cce::dim3(128), h_1, sid_1, kv_start_1, n0_1, len_kv_1, total_kv, dk, buf_dyn_shmem, dv);
        }
      }
    }
    asc_sync_intra_wait(PIPE_MTE3, 0);
    asc_sync_intra_wait(PIPE_MTE3, 1);
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
  }
}

