//===--- cuda_runtime_api.h - CUDA compatibility runtime API ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Host-side CUDA runtime API declarations.  These are declarations only: the
// definitions live in the libcudart shim.  Enum values and type layouts are
// the CUDA 12.8 ones, so that objects compiled here can be linked against
// libcudart.so.12 (the shim) without ABI mismatch.
//
//===----------------------------------------------------------------------===//

#ifndef __CUDA_COMPAT_RUNTIME_API_H__
#define __CUDA_COMPAT_RUNTIME_API_H__

#if defined(__cplusplus)
#include <cstddef>
extern "C" {
#else
#include <stddef.h>
#endif

// NOTE: this list is expanded in M2 against the CUDA 12.8 headers.  Only the
// values needed by the first end-to-end test are spelled out here.
typedef enum cudaError {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorMemoryAllocation = 2,
  cudaErrorInitializationError = 3,
} cudaError_t;

typedef enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaMemcpyDefault = 4,
} cudaMemcpyKind;

typedef struct CUstream_st *cudaStream_t;
typedef struct CUevent_st *cudaEvent_t;

cudaError_t cudaMalloc(void **devPtr, size_t size);
cudaError_t cudaFree(void *devPtr);
cudaError_t cudaMemcpy(void *dst, const void *src, size_t count,
                       cudaMemcpyKind kind);
cudaError_t cudaMemset(void *devPtr, int value, size_t count);
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaGetLastError(void);
cudaError_t cudaPeekAtLastError(void);
const char *cudaGetErrorString(cudaError_t error);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDevice(int *device);
cudaError_t cudaGetDeviceCount(int *count);

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // __CUDA_COMPAT_RUNTIME_API_H__
