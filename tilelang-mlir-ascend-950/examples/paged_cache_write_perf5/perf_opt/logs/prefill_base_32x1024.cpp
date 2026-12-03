#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
__simt_vf__ __launch_bounds__(512) inline void _16bit_kernel_simt_vf_0(__ubuf__ uint8_t* buf_dyn_shmem, int32_t tokens, __gm__ int64_t* Slots, __gm__ bfloat16_t* KPages) {
  if (((int32_t)threadIdx.x) < 32) {
    int64_t condval;
    if ((1 <= tokens)) {
      condval = Slots[min(((((int64_t)((int32_t)block_idx)) * (int64_t)32) + ((int64_t)((int32_t)threadIdx.x))), (((int64_t)tokens) - (int64_t)1))];
    } else {
      condval = (int64_t)0;
    }
    ((__ubuf__ int32_t*)buf_dyn_shmem)[(((int32_t)threadIdx.x) + 32768)] = ((int32_t)condval);
  }
  asc_syncthreads();
  #pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    int32_t slot = ((__ubuf__ int32_t*)buf_dyn_shmem)[(((i * 2) + (((int32_t)threadIdx.x) >> 8)) + 32768)];
    if (((((((int32_t)block_idx) * 32) + (i * 2)) + (((int32_t)threadIdx.x) >> 8)) < tokens) && (0 <= slot)) {
      if (slot < 65536) {
        *(__gm__ uint2*)(KPages + ((slot * 1024) + ((((int32_t)threadIdx.x) & 255) * 4))) = *(__ubuf__ uint2*)(((__ubuf__ bfloat16_t*)buf_dyn_shmem) + ((i * 2048) + (((int32_t)threadIdx.x) * 4)));
      }
    }
  }
}

__simt_vf__ __launch_bounds__(512) inline void _16bit_kernel_simt_vf_1(__ubuf__ uint8_t* buf_dyn_shmem, int32_t tokens, __gm__ int64_t* Slots, __gm__ bfloat16_t* VPages) {
  if (((int32_t)threadIdx.x) < 32) {
    int64_t condval;
    if ((1 <= tokens)) {
      condval = Slots[min(((((int64_t)((int32_t)block_idx)) * (int64_t)32) + ((int64_t)((int32_t)threadIdx.x))), (((int64_t)tokens) - (int64_t)1))];
    } else {
      condval = (int64_t)0;
    }
    ((__ubuf__ int32_t*)buf_dyn_shmem)[(((int32_t)threadIdx.x) + 32800)] = ((int32_t)condval);
  }
  asc_syncthreads();
  #pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    int32_t slot = ((__ubuf__ int32_t*)buf_dyn_shmem)[(((i * 2) + (((int32_t)threadIdx.x) >> 8)) + 32800)];
    if (((((((int32_t)block_idx) * 32) + (i * 2)) + (((int32_t)threadIdx.x) >> 8)) < tokens) && (0 <= slot)) {
      if (slot < 65536) {
        *(__gm__ uint2*)(VPages + ((slot * 1024) + ((((int32_t)threadIdx.x) & 255) * 4))) = *(__ubuf__ uint2*)(((__ubuf__ bfloat16_t*)buf_dyn_shmem) + (((i * 2048) + (((int32_t)threadIdx.x) * 4)) + 32768));
      }
    }
  }
}

extern "C" __global__ __vector__ void _16bit_kernel(__gm__ bfloat16_t* K, __gm__ bfloat16_t* KPages, __gm__ int64_t* Slots, __gm__ bfloat16_t* V, __gm__ bfloat16_t* VPages, int32_t tokens) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[0]))), (__gm__ uint8_t*)((&(K[(((int64_t)((int32_t)block_idx)) * (int64_t)32768)]))), 1, (min(32, (tokens - (((int32_t)block_idx) * 32))) * 2048), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (min(32, (tokens - (((int32_t)block_idx) * 32))) * 2048), (min(32, (tokens - (((int32_t)block_idx) * 32))) * 2048));
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[32768]))), (__gm__ uint8_t*)((&(V[(((int64_t)((int32_t)block_idx)) * (int64_t)32768)]))), 1, (min(32, (tokens - (((int32_t)block_idx) * 32))) * 2048), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (min(32, (tokens - (((int32_t)block_idx) * 32))) * 2048), (min(32, (tokens - (((int32_t)block_idx) * 32))) * 2048));
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  asc_vf_call<_16bit_kernel_simt_vf_0>(cce::dim3(512), buf_dyn_shmem, tokens, Slots, KPages);
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_vf_call<_16bit_kernel_simt_vf_1>(cce::dim3(512), buf_dyn_shmem, tokens, Slots, VPages);
}

