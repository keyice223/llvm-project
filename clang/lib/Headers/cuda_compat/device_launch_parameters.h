//===--- device_launch_parameters.h - CUDA builtin variables ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// CUDA's builtin variables (threadIdx, blockIdx, blockDim, gridDim) and the
// warpSize constant.
//
// Unlike the HIP path, these are not extern variables with storage: each one
// is an empty object whose accessors expand to the AMDGPU workitem /
// workgroup builtins at the point of use.  That keeps the C++14 requirement
// (no inline variables), emits no global storage, and still allows the usual
// `uint3 t = threadIdx;` and `int i = threadIdx.x;` spellings.
//
//===----------------------------------------------------------------------===//

#ifndef __CUDA_COMPAT_DEVICE_LAUNCH_PARAMETERS_H__
#define __CUDA_COMPAT_DEVICE_LAUNCH_PARAMETERS_H__

#include <vector_types.h>

// The workitem builtins only exist when compiling for an AMDGPU target; the
// host pass still has to parse these declarations, so its accessors are
// unreachable stubs.
#if defined(__AMDGCN__)
#include <gpuintrin.h>
#define __CUDA_COMPAT_TID_X() __gpu_thread_id_x()
#define __CUDA_COMPAT_TID_Y() __gpu_thread_id_y()
#define __CUDA_COMPAT_TID_Z() __gpu_thread_id_z()
#define __CUDA_COMPAT_BID_X() __gpu_block_id_x()
#define __CUDA_COMPAT_BID_Y() __gpu_block_id_y()
#define __CUDA_COMPAT_BID_Z() __gpu_block_id_z()
#define __CUDA_COMPAT_NTID_X() __gpu_num_threads_x()
#define __CUDA_COMPAT_NTID_Y() __gpu_num_threads_y()
#define __CUDA_COMPAT_NTID_Z() __gpu_num_threads_z()
#define __CUDA_COMPAT_NBID_X() __gpu_num_blocks_x()
#define __CUDA_COMPAT_NBID_Y() __gpu_num_blocks_y()
#define __CUDA_COMPAT_NBID_Z() __gpu_num_blocks_z()
#else
#define __CUDA_COMPAT_TID_X() 0u
#define __CUDA_COMPAT_TID_Y() 0u
#define __CUDA_COMPAT_TID_Z() 0u
#define __CUDA_COMPAT_BID_X() 0u
#define __CUDA_COMPAT_BID_Y() 0u
#define __CUDA_COMPAT_BID_Z() 0u
#define __CUDA_COMPAT_NTID_X() 0u
#define __CUDA_COMPAT_NTID_Y() 0u
#define __CUDA_COMPAT_NTID_Z() 0u
#define __CUDA_COMPAT_NBID_X() 0u
#define __CUDA_COMPAT_NBID_Y() 0u
#define __CUDA_COMPAT_NBID_Z() 0u
#endif

#define __CUDA_COMPAT_COORD_VAR(__name, __fx, __fy, __fz, __vec)                \
  struct __name##_t {                                                          \
    __declspec(property(get = __get_x)) unsigned int x;                        \
    __declspec(property(get = __get_y)) unsigned int y;                        \
    __declspec(property(get = __get_z)) unsigned int z;                        \
    __device__ unsigned int __get_x() const { return __fx; }                   \
    __device__ unsigned int __get_y() const { return __fy; }                   \
    __device__ unsigned int __get_z() const { return __fz; }                   \
    __device__ operator uint3() const { return uint3{__fx, __fy, __fz}; }      \
    __device__ operator dim3() const {                                         \
      return dim3(__fx, __fy, __fz);                                           \
    }                                                                          \
    __name##_t() = delete;                                                     \
    __device__ __name##_t(const __name##_t &) = delete;                        \
    __device__ void operator=(const __name##_t &) = delete;                    \
    __device__ __name##_t *operator&() const = delete;                         \
  };                                                                           \
  static const __device__ __name##_t __name{};

__CUDA_COMPAT_COORD_VAR(threadIdx, __CUDA_COMPAT_TID_X(), __CUDA_COMPAT_TID_Y(),
                        __CUDA_COMPAT_TID_Z(), uint3)
__CUDA_COMPAT_COORD_VAR(blockIdx, __CUDA_COMPAT_BID_X(), __CUDA_COMPAT_BID_Y(),
                        __CUDA_COMPAT_BID_Z(), uint3)
__CUDA_COMPAT_COORD_VAR(blockDim, __CUDA_COMPAT_NTID_X(), __CUDA_COMPAT_NTID_Y(),
                        __CUDA_COMPAT_NTID_Z(), uint3)
__CUDA_COMPAT_COORD_VAR(gridDim, __CUDA_COMPAT_NBID_X(), __CUDA_COMPAT_NBID_Y(),
                        __CUDA_COMPAT_NBID_Z(), uint3)

#undef __CUDA_COMPAT_COORD_VAR

// warpSize follows the target wavefront, not a user-supplied macro.
struct __cuda_compat_warp_size_t {
  __device__ operator int() const {
#if defined(__AMDGCN__)
    return __builtin_amdgcn_wavefrontsize();
#else
    return 32;
#endif
  }
};

static const __device__ __cuda_compat_warp_size_t warpSize{};

#endif // __CUDA_COMPAT_DEVICE_LAUNCH_PARAMETERS_H__
