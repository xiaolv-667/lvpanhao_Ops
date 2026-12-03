#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void _16bit_kernel(__gm__ bfloat16_t* K, __gm__ bfloat16_t* KPages, __gm__ int64_t* Slots, __gm__ bfloat16_t* V, __gm__ bfloat16_t* VPages, int32_t tokens) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[0]))), (__gm__ uint8_t*)((&(K[(((int64_t)((int32_t)block_idx)) * (int64_t)2048)]))), 1, (min(2, (tokens - (((int32_t)block_idx) * 2))) * 2048), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (min(2, (tokens - (((int32_t)block_idx) * 2))) * 2048), (min(2, (tokens - (((int32_t)block_idx) * 2))) * 2048));
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[2048]))), (__gm__ uint8_t*)((&(V[(((int64_t)((int32_t)block_idx)) * (int64_t)2048)]))), 1, (min(2, (tokens - (((int32_t)block_idx) * 2))) * 2048), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (min(2, (tokens - (((int32_t)block_idx) * 2))) * 2048), (min(2, (tokens - (((int32_t)block_idx) * 2))) * 2048));
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  #pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
    if (((((int32_t)block_idx) * 2) + i) < tokens) {
      ((__ubuf__ int64_t*)buf_dyn_shmem)[(i + 1024)] = Slots[((((int64_t)((int32_t)block_idx)) * (int64_t)2) + ((int64_t)i))];
    }
  }
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  #pragma unroll
  for (int32_t i_1 = 0; i_1 < 2; ++i_1) {
    if (((((int32_t)block_idx) * 2) + i_1) < tokens) {
      int32_t slot = ((int32_t)((__ubuf__ int64_t*)buf_dyn_shmem)[(i_1 + 1024)]);
      if (0 <= slot) {
        if ((0 < (tokens - (((int32_t)block_idx) * 2))) && (slot < 65536)) {
          asc_copy_ub2gm_align((__gm__ uint8_t*)((&(KPages[(slot * 1024)]))), (__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(i_1 * 1024)]))), 1, 2048, static_cast<asc_store_l2_cache_mode>(8), 2048, 2048);
        }
      }
    }
  }
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  #pragma unroll
  for (int32_t i_2 = 0; i_2 < 2; ++i_2) {
    if (((((int32_t)block_idx) * 2) + i_2) < tokens) {
      int32_t slot_1 = ((int32_t)((__ubuf__ int64_t*)buf_dyn_shmem)[(i_2 + 1024)]);
      if (0 <= slot_1) {
        if ((0 < (tokens - (((int32_t)block_idx) * 2))) && (slot_1 < 65536)) {
          asc_copy_ub2gm_align((__gm__ uint8_t*)((&(VPages[(slot_1 * 1024)]))), (__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((i_2 * 1024) + 2048)]))), 1, 2048, static_cast<asc_store_l2_cache_mode>(8), 2048, 2048);
        }
      }
    }
  }
  asc_sync_pipe(PIPE_MTE3);
}

