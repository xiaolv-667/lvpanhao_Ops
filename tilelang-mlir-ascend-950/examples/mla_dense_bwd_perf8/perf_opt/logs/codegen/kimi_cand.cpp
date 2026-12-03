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
  _nl[0] = simd_inst::vneg(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[44672])), 0), v, MODE_ZEROING);
  for (int32_t _i = 0; _i < 48; ++_i) {
    _p32[0] = _nl[0];
    simd_inst::vaxpy((&(_p32[0])), simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_i * 64) + 19968)])), 0), float(0x1.279a74590331cp-4f/*7.216878e-02*/), v, MODE_ZEROING);
    _p32[0] = simd_inst::vexp(_p32[0], _m32, MODE_ZEROING);
    simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(_p32[0], _m16, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((_i * 64) + 83200)])), 0, _m32);
    simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(_p32[0], simd_inst::vsub(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_i * 64) + 23040)])), 0), simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[44736])), 0), _m32, MODE_ZEROING), _m32, MODE_ZEROING), _m16, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((_i * 64) + 86272)])), 0, _m32);
  }
}

__simt_vf__ __launch_bounds__(128) inline void _bwd_main_kernel_simt_vf_0(__ubuf__ uint8_t* buf_dyn_shmem, int32_t w_1, int64_t sid_1, int32_t i_1) {
  #pragma unroll
  for (int32_t i = 0; i < 24; ++i) {
    float p = expf(((((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 19968)] * float(0x1.279a74590331cp-4f/*7.216878e-02*/)) - ((__ubuf__ float*)buf_dyn_shmem)[((((int32_t)threadIdx.x) & 63) + 44672)]));
    float condval;
    if (((((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 3) + (((((int32_t)sid_1) * 3) + (i >> 3)) >> 1)) < 256) & (((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 7) + i_1) < 64)) & ((((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) + (((int32_t)sid_1) * 48)) + (i * 2)) + (((int32_t)threadIdx.x) >> 6)) <= (((i_1 * 128) + ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 64)) + (((int32_t)threadIdx.x) & 63))))) {
      condval = p;
    } else {
      condval = float(0x0p+0f/*0.000000e+00*/);
    }
    ((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 83200)] = ((bfloat16_t)condval);
    float condval_1;
    if (((((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 3) + (((((int32_t)sid_1) * 3) + (i >> 3)) >> 1)) < 256) & (((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 7) + i_1) < 64)) & ((((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) + (((int32_t)sid_1) * 48)) + (i * 2)) + (((int32_t)threadIdx.x) >> 6)) <= (((i_1 * 128) + ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 64)) + (((int32_t)threadIdx.x) & 63))))) {
      float condval_2;
      if (((((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 3) + (((((int32_t)sid_1) * 3) + (i >> 3)) >> 1)) < 256) & (((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 7) + i_1) < 64)) & ((((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) + (((int32_t)sid_1) * 48)) + (i * 2)) + (((int32_t)threadIdx.x) >> 6)) <= (((i_1 * 128) + ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 64)) + (((int32_t)threadIdx.x) & 63))))) {
        condval_2 = p;
      } else {
        condval_2 = float(0x0p+0f/*0.000000e+00*/);
      }
      condval_1 = (condval_2 * (((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 23040)] - ((__ubuf__ float*)buf_dyn_shmem)[((((int32_t)threadIdx.x) & 63) + 44736)]));
    } else {
      condval_1 = float(0x0p+0f/*0.000000e+00*/);
    }
    float dsv = condval_1;
    ((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 86272)] = ((bfloat16_t)dsv);
  }
}

__simd_vf__ inline void _bwd_main_kernel_simd_vf_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  vector_f32 _p32[1];
  vector_f32 _nl[1];
  vector_bool _m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool _m16 = asc_create_mask_b16(PAT_ALL);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  _nl[0] = simd_inst::vneg(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[44800])), 0), v, MODE_ZEROING);
  for (int32_t _i = 0; _i < 48; ++_i) {
    _p32[0] = _nl[0];
    simd_inst::vaxpy((&(_p32[0])), simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_i * 64) + 26112)])), 0), float(0x1.279a74590331cp-4f/*7.216878e-02*/), v, MODE_ZEROING);
    _p32[0] = simd_inst::vexp(_p32[0], _m32, MODE_ZEROING);
    simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(_p32[0], _m16, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((_i * 64) + 83200)])), 0, _m32);
    simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(_p32[0], simd_inst::vsub(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_i * 64) + 29184)])), 0), simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[44864])), 0), _m32, MODE_ZEROING), _m32, MODE_ZEROING), _m16, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((_i * 64) + 86272)])), 0, _m32);
  }
}

__simt_vf__ __launch_bounds__(128) inline void _bwd_main_kernel_simt_vf_1(__ubuf__ uint8_t* buf_dyn_shmem, int32_t w_1, int64_t sid_1, int32_t i_1) {
  #pragma unroll
  for (int32_t i = 0; i < 24; ++i) {
    float p = expf(((((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 26112)] * float(0x1.279a74590331cp-4f/*7.216878e-02*/)) - ((__ubuf__ float*)buf_dyn_shmem)[((((int32_t)threadIdx.x) & 63) + 44800)]));
    float condval;
    if (((((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 3) + (((((int32_t)sid_1) * 3) + (i >> 3)) >> 1)) < 256) & (bool)1) & ((((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) + (((int32_t)sid_1) * 48)) + (i * 2)) + (((int32_t)threadIdx.x) >> 6)) <= ((((i_1 * 128) + ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 64)) + (((int32_t)threadIdx.x) & 63)) + 64)))) {
      condval = p;
    } else {
      condval = float(0x0p+0f/*0.000000e+00*/);
    }
    ((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 83200)] = ((bfloat16_t)condval);
    float condval_1;
    if (((((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 3) + (((((int32_t)sid_1) * 3) + (i >> 3)) >> 1)) < 256) & (bool)1) & ((((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) + (((int32_t)sid_1) * 48)) + (i * 2)) + (((int32_t)threadIdx.x) >> 6)) <= ((((i_1 * 128) + ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 64)) + (((int32_t)threadIdx.x) & 63)) + 64)))) {
      float condval_2;
      if (((((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 3) + (((((int32_t)sid_1) * 3) + (i >> 3)) >> 1)) < 256) & (bool)1) & ((((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) + (((int32_t)sid_1) * 48)) + (i * 2)) + (((int32_t)threadIdx.x) >> 6)) <= ((((i_1 * 128) + ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 64)) + (((int32_t)threadIdx.x) & 63)) + 64)))) {
        condval_2 = p;
      } else {
        condval_2 = float(0x0p+0f/*0.000000e+00*/);
      }
      condval_1 = (condval_2 * (((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 29184)] - ((__ubuf__ float*)buf_dyn_shmem)[((((int32_t)threadIdx.x) & 63) + 44864)]));
    } else {
      condval_1 = float(0x0p+0f/*0.000000e+00*/);
    }
    float dsv = condval_1;
    ((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((i * 128) + ((int32_t)threadIdx.x)) + 86272)] = ((bfloat16_t)dsv);
  }
}

__simt_vf__ __launch_bounds__(128) inline void _bwd_main_kernel_simt_vf_2(__ubuf__ uint8_t* buf_dyn_shmem) {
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

extern "C" __global__ __mix__(1, 2) void _bwd_main_kernel(__gm__ float* delta, __gm__ bfloat16_t* dk, __gm__ bfloat16_t* dout, __gm__ float* dq_acc, __gm__ bfloat16_t* dv, __gm__ bfloat16_t* k, __gm__ float* lse, __gm__ bfloat16_t* q, __gm__ bfloat16_t* v) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ uint8_t *buf_dyn_l0c = (__cc__ uint8_t *)0;
  __cb__ uint8_t *buf_dyn_l0b = (__cb__ uint8_t *)0;
  __ca__ uint8_t *buf_dyn_l0a = (__ca__ uint8_t *)0;
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  if ASC_IS_AIC {
    asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(0));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(1));
    asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(2));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(3));
    asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(3));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(4));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(5));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
    for (int32_t w = 0; w < ((5531 - ((int32_t)block_idx)) / 28); ++w) {
      asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
      asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 36864) + (min(96, (8192 - ((((w * 28) + ((int32_t)block_idx)) % 86) * 96))) * 32)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>(8), .blk_num = static_cast<uint64_t>(max(0, (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) - 8096))), .dst_gap = static_cast<uint64_t>((96 - max(0, (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) - 8096))))});
      asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(96), 0);
      asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(k[(((((w * 28) + ((int32_t)block_idx)) % 86) * 1179648) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 192))])), 24576, static_cast<asc_load_l2_cache_mode>(0), min(96, (8192 - ((((w * 28) + ((int32_t)block_idx)) % 86) * 96))), 192, 0, 0);
      asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(96), 0);
      asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 36864), (&(v[(((((w * 28) + ((int32_t)block_idx)) % 86) * 786432) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 128))])), 16384, static_cast<asc_load_l2_cache_mode>(0), min(96, (8192 - ((((w * 28) + ((int32_t)block_idx)) % 86) * 96))), 128, 0, 0);
      asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1) + (min(96, (8192 - ((((w * 28) + ((int32_t)block_idx)) % 86) * 96))) * 32)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>(12), .blk_num = static_cast<uint64_t>(max(0, (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) - 8096))), .dst_gap = static_cast<uint64_t>((96 - max(0, (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) - 8096))))});
      asc_lock(PIPE_MTE2, 2, ASC_LOCK_NON_BLOCK);
      asc_unlock(PIPE_MTE2, 2, ASC_LOCK_NON_BLOCK);
      asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
      asc_fill_l1((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432) + (((min(96, (8192 - ((((w * 28) + ((int32_t)block_idx)) % 86) * 96))) + 15) >> 4) * 6144)), (uint32_t)((uint32_t)0), { .repeat = static_cast<uint64_t>((6 - ((min(96, (8192 - ((((w * 28) + ((int32_t)block_idx)) % 86) * 96))) + 15) >> 4))), .blk_num = static_cast<uint64_t>(192), .dst_gap = static_cast<uint64_t>(0)});
      asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(192), 0);
      asc_copy_gm2l1_dn2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432), (&(k[(((((w * 28) + ((int32_t)block_idx)) % 86) * 1179648) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 192))])), 24576, static_cast<asc_load_l2_cache_mode>(0), 192, min(96, (8192 - ((((w * 28) + ((int32_t)block_idx)) % 86) * 96))), 0, 0);
      for (int32_t i = 0; i < ((129 - (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) >> 1); ++i) {
        asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
        asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 49152), (&(q[(((i * 1572864) + ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 786432)) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 192))])), 24576, static_cast<asc_load_l2_cache_mode>(0), 64, 192, 0, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(5));
        asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
        asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 98304), (&(dout[(((i * 1048576) + ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 524288)) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 128))])), 16384, static_cast<asc_load_l2_cache_mode>(0), 64, 128, 0, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(4));
        if (i == 0) {
          asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(5));
        }
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
        asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(192), 0);
        asc_copy_gm2l1_dn2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 61440), (&(q[(((i * 1572864) + ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 786432)) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 192))])), 24576, static_cast<asc_load_l2_cache_mode>(0), 192, 64, 0, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(3));
        if (i == 0) {
          asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(4));
        }
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
        asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
        asc_copy_gm2l1_dn2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 106496), (&(dout[(((i * 1048576) + ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 524288)) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 128))])), 16384, static_cast<asc_load_l2_cache_mode>(0), 128, 64, 0, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2));
        if (i == 0) {
          asc_lock(PIPE_MTE1, 2, ASC_LOCK_BLOCK);
          asc_unlock(PIPE_MTE1, 2, ASC_LOCK_BLOCK);
        }
        asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1), 0, 0, 6, 12, 6, 6);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(5));
        asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 49152), 0, 0, 4, 12, 4, 4);
        asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(3));
        if (i == 0) {
          asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
        }
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
        asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432), 0, 0, 12, 6, 12, 12);
        asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(2));
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(3));
        asc_mmad(((__cc__ float*)buf_dyn_l0c + 43008), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), 96, 192, 64, 0, 1, 0, (bool)1);
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));
        asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(5));
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
        asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 36864), 0, 0, 6, 8, 6, 6);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(4));
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));
        asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 98304), 0, 0, 4, 8, 4, 4);
        asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(2));
        asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(1));
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(2));
        asc_mmad(((__cc__ float*)buf_dyn_l0c + 49152), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), 96, 128, 64, 0, 1, 0, (bool)1);
        asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(4));
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
        asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(5));
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[19968])), ((__cc__ float*)buf_dyn_l0c + 43008), 64, 96, 64, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
        asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(6));
        asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(4));
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[23040])), ((__cc__ float*)buf_dyn_l0c + 49152), 64, 96, 64, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
        asc_sync_intra_arrive(PIPE_FIX, 5);
        asc_sync_intra_arrive(PIPE_FIX, 21);
        asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(5));
        asc_sync_intra_wait(PIPE_MTE1, 16);
        asc_sync_intra_wait(PIPE_MTE1, 0);
        if (0 < i) {
          asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)buf_dyn_l0a + 24576), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 149504), 0, 0, 6, 4, 6, 4);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        if (i == 0) {
          asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(3));
        }
        asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(0));
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        if (0 < i) {
          asc_mmad(((__cc__ float*)buf_dyn_l0c + 18432), ((__ca__ bfloat16_t*)buf_dyn_l0a + 24576), ((__cb__ bfloat16_t*)buf_dyn_l0b), 64, 96, 192, 0, 1, 0, (bool)1);
        }
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
        asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(3));
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
        if (0 < i) {
          asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 149504), 0, 0, 6, 4, 6, 6);
        }
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
        if (0 < i) {
          asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 86016), 0, 0, 12, 4, 12, 12);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        asc_lock(PIPE_MTE1, 1, ASC_LOCK_NON_BLOCK);
        asc_unlock(PIPE_MTE1, 1, ASC_LOCK_NON_BLOCK);
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        if (0 < i) {
          asc_mmad(((__cc__ float*)buf_dyn_l0c), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 192, 0, 1, 0, (bool)0);
        }
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
        if (0 < i) {
          asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 143360), 0, 0, 6, 4, 6, 6);
        }
        asc_sync_intra_arrive(PIPE_MTE1, 3);
        asc_sync_intra_arrive(PIPE_MTE1, 19);
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
        if (0 < i) {
          asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 122880), 0, 0, 8, 4, 8, 8);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        asc_lock(PIPE_MTE1, 0, ASC_LOCK_NON_BLOCK);
        asc_unlock(PIPE_MTE1, 0, ASC_LOCK_NON_BLOCK);
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        if (0 < i) {
          asc_mmad(((__cc__ float*)buf_dyn_l0c + 30720), ((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 128, 0, 1, 0, (bool)0);
        }
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
        if (0 < i) {
          asc_set_atomic_add_float();
        }
        asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(3));
        if (0 < i) {
          asc_set_l0c_copy_nz_para(1, 0, 0);
          asc_copy_l0c2gm((&(dq_acc[((((i * 1572864) + ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 786432)) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 192)) - 786432)])), ((__cc__ float*)buf_dyn_l0c + 18432), 192, 64, 12288, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
        }
        asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(4));
        if (0 < i) {
          asc_set_atomic_none();
        }
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(3));
          asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
          asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 73728), (&(q[((((i * 1572864) + ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 786432)) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 192)) + 786432)])), 24576, static_cast<asc_load_l2_cache_mode>(0), 64, 192, 0, 0);
          asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(1));
          asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2));
          asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
          asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 114688), (&(dout[((((i * 1048576) + ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 524288)) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 128)) + 524288)])), 16384, static_cast<asc_load_l2_cache_mode>(0), 64, 128, 0, 0);
          asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        }
        asc_lock(PIPE_MTE2, 1, ASC_LOCK_BLOCK);
        asc_unlock(PIPE_MTE2, 1, ASC_LOCK_BLOCK);
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(192), 0);
          asc_copy_gm2l1_dn2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 86016), (&(q[((((i * 1572864) + ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 786432)) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 192)) + 786432)])), 24576, static_cast<asc_load_l2_cache_mode>(0), 192, 64, 0, 0);
        }
        if (((129 - (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) >> 1) == (i + 1)) {
          asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7));
        }
        asc_lock(PIPE_MTE2, 0, ASC_LOCK_BLOCK);
        asc_unlock(PIPE_MTE2, 0, ASC_LOCK_BLOCK);
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
          asc_copy_gm2l1_dn2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 122880), (&(dout[((((i * 1048576) + ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 524288)) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 128)) + 524288)])), 16384, static_cast<asc_load_l2_cache_mode>(0), 128, 64, 0, 0);
        }
        if (((129 - (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) >> 1) == (i + 1)) {
          asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6));
        }
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1), 0, 0, 6, 12, 6, 6);
          asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(1));
          asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 73728), 0, 0, 4, 12, 4, 4);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(3));
        }
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432), 0, 0, 12, 6, 12, 12);
        }
        asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(6));
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_mmad(((__cc__ float*)buf_dyn_l0c + 43008), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), 96, 192, 64, 0, 1, 0, (bool)1);
        }
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));
        asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(2));
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 36864), 0, 0, 6, 8, 6, 6);
        }
        if (((129 - (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) >> 1) == (i + 1)) {
          asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
        }
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        }
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 114688), 0, 0, 4, 8, 4, 4);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2));
        }
        asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(5));
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_mmad(((__cc__ float*)buf_dyn_l0c + 49152), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b + 18432), 96, 128, 64, 0, 1, 0, (bool)1);
        }
        asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(1));
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_sync_intra_wait(PIPE_FIX, 17);
          asc_sync_intra_wait(PIPE_FIX, 1);
        }
        asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(2));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_set_l0c_copy_nz_para(1, 0, 0);
          asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[26112])), ((__cc__ float*)buf_dyn_l0c + 43008), 64, 96, 64, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
        }
        asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(2));
        asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(1));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_set_l0c_copy_nz_para(1, 0, 0);
          asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[29184])), ((__cc__ float*)buf_dyn_l0c + 49152), 64, 96, 64, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
          asc_sync_intra_arrive(PIPE_FIX, 2);
          asc_sync_intra_arrive(PIPE_FIX, 18);
        }
        asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(1));
        asc_sync_intra_wait(PIPE_MTE1, 20);
        asc_sync_intra_wait(PIPE_MTE1, 4);
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)buf_dyn_l0a + 24576), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 137216), 0, 0, 6, 4, 6, 4);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(4));
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_mmad(((__cc__ float*)buf_dyn_l0c + 18432), ((__ca__ bfloat16_t*)buf_dyn_l0a + 24576), ((__cb__ bfloat16_t*)buf_dyn_l0b), 64, 96, 192, 0, 1, 0, (bool)1);
        }
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
        asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 137216), 0, 0, 6, 4, 6, 6);
        }
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(3));
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 61440), 0, 0, 12, 4, 12, 12);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_mmad(((__cc__ float*)buf_dyn_l0c), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 192, 0, 1, 0, (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) == (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)));
        }
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 131072), 0, 0, 6, 4, 6, 6);
        }
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2));
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 106496), 0, 0, 8, 4, 8, 8);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_mmad(((__cc__ float*)buf_dyn_l0c + 30720), ((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 128, 0, 1, 0, (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) == (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)));
        }
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
        if (((129 - (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) >> 1) == (i + 1)) {
          asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(7));
        }
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_set_atomic_add_float();
        }
        asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_set_l0c_copy_nz_para(1, 0, 0);
          asc_copy_l0c2gm((&(dq_acc[(((i * 1572864) + ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 786432)) + ((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 192))])), ((__cc__ float*)buf_dyn_l0c + 18432), 192, 64, 12288, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
        }
        asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(0));
        if (((129 - (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) >> 1) == (i + 1)) {
          asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(7));
        }
        if (((i * 2) + (((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_set_atomic_none();
        }
      }
      int32_t rmod = (((int32_t)block_idx) % 2);
      int32_t rdiv = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_1 = (((rmod <= 0) ? rdiv : (rdiv - 1)) % 2);
      if ((((rmod_1 <= 0) ? rmod_1 : (rmod_1 - 2)) * -1) == 1) {
        asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 137216), 0, 0, 6, 4, 6, 6);
      }
      asc_sync_intra_wait(PIPE_MTE1, 23);
      asc_sync_intra_wait(PIPE_MTE1, 7);
      int32_t rmod_2 = (((int32_t)block_idx) % 2);
      int32_t rdiv_1 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_3 = (((rmod_2 <= 0) ? rdiv_1 : (rdiv_1 - 1)) % 2);
      if (-1 < ((rmod_3 <= 0) ? rmod_3 : (rmod_3 - 2))) {
        asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 149504), 0, 0, 6, 4, 6, 6);
      }
      asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(7));
      int32_t rmod_4 = (((int32_t)block_idx) % 2);
      int32_t rdiv_2 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_5 = (((rmod_4 <= 0) ? rdiv_2 : (rdiv_2 - 1)) % 2);
      if ((((rmod_5 <= 0) ? rmod_5 : (rmod_5 - 2)) * -1) == 1) {
        asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432), 0, 0, 12, 6, 12, 12);
      }
      int32_t rmod_6 = (((int32_t)block_idx) % 2);
      int32_t rdiv_3 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_7 = (((rmod_6 <= 0) ? rdiv_3 : (rdiv_3 - 1)) % 2);
      if (-1 < ((rmod_7 <= 0) ? rmod_7 : (rmod_7 - 2))) {
        asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)buf_dyn_l0a + 24576), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 149504), 0, 0, 6, 4, 6, 4);
        asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 18432), 0, 0, 12, 6, 12, 12);
      }
      asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(7));
      asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
      asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(7));
      asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(7));
      int32_t rmod_8 = (((int32_t)block_idx) % 2);
      int32_t rdiv_4 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_9 = (((rmod_8 <= 0) ? rdiv_4 : (rdiv_4 - 1)) % 2);
      if (-1 < ((rmod_9 <= 0) ? rmod_9 : (rmod_9 - 2))) {
        asc_mmad(((__cc__ float*)buf_dyn_l0c + 18432), ((__ca__ bfloat16_t*)buf_dyn_l0a + 24576), ((__cb__ bfloat16_t*)buf_dyn_l0b), 64, 96, 192, 0, 1, 0, (bool)1);
      }
      asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(6));
      int32_t rmod_10 = (((int32_t)block_idx) % 2);
      int32_t rdiv_5 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_11 = (((rmod_10 <= 0) ? rdiv_5 : (rdiv_5 - 1)) % 2);
      if ((((rmod_11 <= 0) ? rmod_11 : (rmod_11 - 2)) * -1) == 1) {
        asc_set_atomic_add_float();
      }
      asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7));
      asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(6));
      int32_t rmod_12 = (((int32_t)block_idx) % 2);
      int32_t rdiv_6 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_13 = (((rmod_12 <= 0) ? rdiv_6 : (rdiv_6 - 1)) % 2);
      if (-1 < ((rmod_13 <= 0) ? rmod_13 : (rmod_13 - 2))) {
        asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 86016), 0, 0, 12, 4, 12, 12);
      }
      int32_t rmod_14 = (((int32_t)block_idx) % 2);
      int32_t rdiv_7 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_15 = (((rmod_14 <= 0) ? rdiv_7 : (rdiv_7 - 1)) % 2);
      if ((((rmod_15 <= 0) ? rmod_15 : (rmod_15 - 2)) * -1) == 1) {
        asc_copy_l12l0a_transpose(((__ca__ bfloat16_t*)buf_dyn_l0a + 24576), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 137216), 0, 0, 6, 4, 6, 4);
      }
      asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(6));
      asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(6));
      int32_t rmod_16 = (((int32_t)block_idx) % 2);
      int32_t rdiv_8 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_17 = (((rmod_16 <= 0) ? rdiv_8 : (rdiv_8 - 1)) % 2);
      if ((((rmod_17 <= 0) ? rmod_17 : (rmod_17 - 2)) * -1) == 1) {
        asc_mmad(((__cc__ float*)buf_dyn_l0c + 18432), ((__ca__ bfloat16_t*)buf_dyn_l0a + 24576), ((__cb__ bfloat16_t*)buf_dyn_l0b), 64, 96, 192, 0, 1, 0, (bool)1);
      }
      asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(5));
      int32_t rmod_18 = (((int32_t)block_idx) % 2);
      int32_t rdiv_9 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_19 = (((rmod_18 <= 0) ? rdiv_9 : (rdiv_9 - 1)) % 2);
      if ((((rmod_19 <= 0) ? rmod_19 : (rmod_19 - 2)) * -1) == 1) {
        asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 131072), 0, 0, 6, 4, 6, 6);
      }
      asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(5));
      int32_t rmod_20 = (((int32_t)block_idx) % 2);
      int32_t rdiv_10 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_21 = (((rmod_20 <= 0) ? rdiv_10 : (rdiv_10 - 1)) % 2);
      if ((((rmod_21 <= 0) ? rmod_21 : (rmod_21 - 2)) * -1) == 1) {
        asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 61440), 0, 0, 12, 4, 12, 12);
      }
      asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(5));
      asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(5));
      asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(5));
      int32_t rmod_22 = (((int32_t)block_idx) % 2);
      int32_t rdiv_11 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_23 = (((rmod_22 <= 0) ? rdiv_11 : (rdiv_11 - 1)) % 2);
      if ((((rmod_23 <= 0) ? rmod_23 : (rmod_23 - 2)) * -1) == 1) {
        asc_mmad(((__cc__ float*)buf_dyn_l0c), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 192, 0, 1, 0, ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) == 127));
      }
      int32_t rmod_24 = (((int32_t)block_idx) % 2);
      int32_t rdiv_12 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_25 = (((rmod_24 <= 0) ? rdiv_12 : (rdiv_12 - 1)) % 2);
      if (-1 < ((rmod_25 <= 0) ? rmod_25 : (rmod_25 - 2))) {
        asc_mmad(((__cc__ float*)buf_dyn_l0c), ((__ca__ bfloat16_t*)buf_dyn_l0a), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 192, 0, 1, 0, ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) == 127));
      }
      asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
      asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6));
      asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
      int32_t rmod_26 = (((int32_t)block_idx) % 2);
      int32_t rdiv_13 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_27 = (((rmod_26 <= 0) ? rdiv_13 : (rdiv_13 - 1)) % 2);
      if (-1 < ((rmod_27 <= 0) ? rmod_27 : (rmod_27 - 2))) {
        asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 122880), 0, 0, 8, 4, 8, 8);
        asc_copy_l12l0a(((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 143360), 0, 0, 6, 4, 6, 6);
      }
      int32_t rmod_28 = (((int32_t)block_idx) % 2);
      int32_t rdiv_14 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_29 = (((rmod_28 <= 0) ? rdiv_14 : (rdiv_14 - 1)) % 2);
      if ((((rmod_29 <= 0) ? rmod_29 : (rmod_29 - 2)) * -1) == 1) {
        asc_copy_l12l0b(((__cb__ bfloat16_t*)buf_dyn_l0b), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 106496), 0, 0, 8, 4, 8, 8);
      }
      asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(4));
      asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(4));
      asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(4));
      int32_t rmod_30 = (((int32_t)block_idx) % 2);
      int32_t rdiv_15 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_31 = (((rmod_30 <= 0) ? rdiv_15 : (rdiv_15 - 1)) % 2);
      if ((((rmod_31 <= 0) ? rmod_31 : (rmod_31 - 2)) * -1) == 1) {
        asc_mmad(((__cc__ float*)buf_dyn_l0c + 30720), ((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 128, 0, 1, 0, ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) == 127));
      }
      int32_t rmod_32 = (((int32_t)block_idx) % 2);
      int32_t rdiv_16 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_33 = (((rmod_32 <= 0) ? rdiv_16 : (rdiv_16 - 1)) % 2);
      if (-1 < ((rmod_33 <= 0) ? rmod_33 : (rmod_33 - 2))) {
        asc_mmad(((__cc__ float*)buf_dyn_l0c + 30720), ((__ca__ bfloat16_t*)buf_dyn_l0a + 18432), ((__cb__ bfloat16_t*)buf_dyn_l0b), 96, 64, 128, 0, 1, 0, ((((((w * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) == 127));
      }
      asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(6));
      asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
      asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(6));
      asc_set_l0c_copy_nz_para(1, 0, 0);
      asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[9216])), ((__cc__ float*)buf_dyn_l0c + 30720), 128, 96, 128, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
      asc_set_l0c_copy_nz_para(1, 0, 0);
      asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[0])), ((__cc__ float*)buf_dyn_l0c), 192, 96, 192, 96, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
      asc_sync_intra_arrive(PIPE_FIX, 6);
      asc_sync_intra_arrive(PIPE_FIX, 22);
      int32_t rmod_34 = (((int32_t)block_idx) % 2);
      int32_t rdiv_17 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_35 = (((rmod_34 <= 0) ? rdiv_17 : (rdiv_17 - 1)) % 2);
      if ((((rmod_35 <= 0) ? rmod_35 : (rmod_35 - 2)) * -1) == 1) {
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2gm((&(dq_acc[(((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 192) + 99876864)])), ((__cc__ float*)buf_dyn_l0c + 18432), 192, 64, 12288, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
        asc_set_atomic_none();
      }
      int32_t rmod_36 = (((int32_t)block_idx) % 2);
      int32_t rdiv_18 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_37 = (((rmod_36 <= 0) ? rdiv_18 : (rdiv_18 - 1)) % 2);
      if (-1 < ((rmod_37 <= 0) ? rmod_37 : (rmod_37 - 2))) {
        asc_set_atomic_add_float();
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2gm((&(dq_acc[(((((w * 14) + (((int32_t)block_idx) >> 1)) / 43) * 192) + 99876864)])), ((__cc__ float*)buf_dyn_l0c + 18432), 192, 64, 12288, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
      }
      asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(3));
      int32_t rmod_38 = (((int32_t)block_idx) % 2);
      int32_t rdiv_19 = ((((w * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_39 = (((rmod_38 <= 0) ? rdiv_19 : (rdiv_19 - 1)) % 2);
      if (-1 < ((rmod_39 <= 0) ? rmod_39 : (rmod_39 - 2))) {
        asc_set_atomic_none();
      }
    }
    asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_intra_wait(PIPE_MTE1, 0);
    asc_sync_intra_wait(PIPE_MTE1, 16);
    asc_sync_intra_wait(PIPE_FIX, 1);
    asc_sync_intra_wait(PIPE_FIX, 17);
    asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(1));
    asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(2));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(3));
    asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(3));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(4));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(5));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
  }
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    asc_sync_intra_arrive(PIPE_MTE3, 0);
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_intra_arrive(PIPE_V, 1);
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
    int64_t sid_1 = asc_get_sub_block_id();
    for (int32_t w_1 = 0; w_1 < ((5531 - ((int32_t)block_idx)) / 28); ++w_1) {
      for (int32_t i_1 = 0; i_1 < ((129 - (((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) >> 1); ++i_1) {
        asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
        asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[44672]))), (__gm__ uint8_t*)((&(lse[((((((w_1 * 14) + (((int32_t)block_idx) >> 1)) / 43) * 8192) + (i_1 * 128)) + ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 64))]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
        asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[44736]))), (__gm__ uint8_t*)((&(delta[((((((w_1 * 14) + (((int32_t)block_idx) >> 1)) / 43) * 8192) + (i_1 * 128)) + ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 64))]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        asc_sync_intra_wait(PIPE_V, 5);
        if ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) <= 84) & (-127 <= ((0 - (((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) - (i_1 * 2)))) & ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) + 95) < ((i_1 * 128) + ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 64)))) {
          _bwd_main_kernel_simd_vf_0(buf_dyn_shmem);
        }
        if (!((((((w_1 * 28) + ((int32_t)block_idx)) % 86) <= 84) & (-127 <= ((0 - (((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) - (i_1 * 2)))) & ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) + 95) < ((i_1 * 128) + ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 64))))) {
          asc_vf_call<_bwd_main_kernel_simt_vf_0>(cce::dim3(128), buf_dyn_shmem, w_1, sid_1, i_1);
        }
        asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
        ascend_nd2nz_scatter<48, 64, bfloat16_t, bfloat16_t>((__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[83200]))), (__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[70656]))));
        asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(3));
        asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(3));
        asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((sid * 768) + 131072))), (__ubuf__ void*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[70656]))), 4, 48, 1, 48);
        ascend_nd2nz_scatter<48, 64, bfloat16_t, bfloat16_t>((__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[86272]))), (__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[73792]))));
        asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
        asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
        asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((sid * 768) + 137216))), (__ubuf__ void*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[73792]))), 4, 48, 1, 48);
        asc_sync_intra_arrive(PIPE_MTE3, 4);
        if (0 < i_1) {
          asc_set_atomic_add_float();
          asc_set_atomic_none();
        }
        if (((i_1 * 2) + (((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
          asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[44800]))), (__gm__ uint8_t*)((&(lse[(((((((w_1 * 14) + (((int32_t)block_idx) >> 1)) / 43) * 8192) + (i_1 * 128)) + ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 64)) + 64)]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
          asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[44864]))), (__gm__ uint8_t*)((&(delta[(((((((w_1 * 14) + (((int32_t)block_idx) >> 1)) / 43) * 8192) + (i_1 * 128)) + ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 64)) + 64)]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
          asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        }
        int8_t fast = ((int8_t)(bool)0);
        if (((i_1 * 2) + (((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          fast = ((int8_t)(((((w_1 * 28) + ((int32_t)block_idx)) % 86) <= 84) & (bool)1));
        }
        int8_t fast_1 = ((int8_t)(bool)0);
        if (((i_1 * 2) + (((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          fast_1 = ((int8_t)(((bool)fast) & (((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 3) - ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6) * 2)) - (i_1 * 4)) < 0)));
          asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
          asc_sync_intra_wait(PIPE_V, 2);
          if ((bool)fast_1) {
            _bwd_main_kernel_simd_vf_1(buf_dyn_shmem);
          }
          if (!((bool)fast_1)) {
            asc_vf_call<_bwd_main_kernel_simt_vf_1>(cce::dim3(128), buf_dyn_shmem, w_1, sid_1, i_1);
          }
          asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
          asc_sync_intra_arrive(PIPE_V, 1);
          asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
          ascend_nd2nz_scatter<48, 64, bfloat16_t, bfloat16_t>((__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[83200]))), (__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[76928]))));
          asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
        }
        asc_sync_intra_wait(PIPE_MTE3, 3);
        if (((i_1 * 2) + (((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
          asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((sid * 768) + 143360))), (__ubuf__ void*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[76928]))), 4, 48, 1, 48);
          asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
          asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
          ascend_nd2nz_scatter<48, 64, bfloat16_t, bfloat16_t>((__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[86272]))), (__ubuf__ bfloat16_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[80064]))));
          asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
          asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
          asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((sid * 768) + 149504))), (__ubuf__ void*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[80064]))), 4, 48, 1, 48);
        }
        asc_sync_intra_arrive(PIPE_MTE3, 0);
        if (((i_1 * 2) + (((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
        }
        if (((129 - (((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) >> 1) == (i_1 + 1)) {
          asc_sync_intra_arrive(PIPE_MTE3, 7);
        }
        if (((i_1 * 2) + (((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96) >> 6)) < 127) {
          asc_set_atomic_add_float();
          asc_set_atomic_none();
        }
      }
      int32_t rmod_40 = (((int32_t)block_idx) % 2);
      int32_t rdiv_20 = ((((w_1 * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_41 = (((rmod_40 <= 0) ? rdiv_20 : (rdiv_20 - 1)) % 2);
      if ((((rmod_41 <= 0) ? rmod_41 : (rmod_41 - 2)) * -1) == 1) {
        asc_set_atomic_add_float();
        asc_set_atomic_none();
      }
      int32_t rmod_42 = (((int32_t)block_idx) % 2);
      int32_t rdiv_21 = ((((w_1 * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_43 = (((rmod_42 <= 0) ? rdiv_21 : (rdiv_21 - 1)) % 2);
      if (-1 < ((rmod_43 <= 0) ? rmod_43 : (rmod_43 - 2))) {
        asc_set_atomic_add_float();
      }
      asc_sync_intra_wait(PIPE_V, 6);
      asc_vf_call<_bwd_main_kernel_simt_vf_2>(cce::dim3(128), buf_dyn_shmem);
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
      int32_t rmod_44 = (((int32_t)block_idx) % 2);
      int32_t rdiv_22 = ((((w_1 * 28) + ((int32_t)block_idx)) % 86) / -2);
      int32_t rmod_45 = (((rmod_44 <= 0) ? rdiv_22 : (rdiv_22 - 1)) % 2);
      if (-1 < ((rmod_45 <= 0) ? rmod_45 : (rmod_45 - 2))) {
        asc_set_atomic_none();
      }
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
      if ((((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 3) + ((((int32_t)sid_1) * 3) >> 1)) < 256) {
        asc_copy_ub2gm_align((__gm__ uint8_t*)((&(dk[((((((((int64_t)w_1) * (int64_t)28) + ((int64_t)((int32_t)block_idx))) % (int64_t)86) * (int64_t)1179648) + (sid_1 * (int64_t)589824)) + ((((((int64_t)w_1) * (int64_t)14) + (((int64_t)((int32_t)block_idx)) >> (int64_t)1)) / (int64_t)43) * (int64_t)192))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[30720]))), min(48, max(((8192 - (((int32_t)sid_1) * 48)) - ((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96)), 0)), 384, static_cast<asc_store_l2_cache_mode>(4), 24576, 384);
        asc_copy_ub2gm_align((__gm__ uint8_t*)((&(dv[((((((((int64_t)w_1) * (int64_t)28) + ((int64_t)((int32_t)block_idx))) % (int64_t)86) * (int64_t)786432) + (sid_1 * (int64_t)393216)) + ((((((int64_t)w_1) * (int64_t)14) + (((int64_t)((int32_t)block_idx)) >> (int64_t)1)) / (int64_t)43) * (int64_t)128))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[64512]))), min(48, max(((8192 - (((int32_t)sid_1) * 48)) - ((((w_1 * 28) + ((int32_t)block_idx)) % 86) * 96)), 0)), 256, static_cast<asc_store_l2_cache_mode>(4), 16384, 256);
      }
    }
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  }
}

