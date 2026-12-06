//===--- __clang_cuda_compat_runtime_wrapper.h - compat entry --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Entry point force-included by the driver in CUDA compatibility mode, on both
// the host and the device pass (mirroring how clang CUDA includes
// __clang_cuda_runtime_wrapper.h and HIP includes
// __clang_hip_runtime_wrapper.h).  It must not be included by users.
//
//===----------------------------------------------------------------------===//

#ifndef __CLANG_CUDA_COMPAT_RUNTIME_WRAPPER_H__
#define __CLANG_CUDA_COMPAT_RUNTIME_WRAPPER_H__

#if !defined(__CUDA__)
#error "this header is for use with clang's CUDA compatibility mode only"
#endif

#include <__clang_gpu_runtime_wrapper.h>
#include <cuda_runtime.h>

#endif // __CLANG_CUDA_COMPAT_RUNTIME_WRAPPER_H__
