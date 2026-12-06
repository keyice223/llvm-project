//===--- cuda_runtime.h - CUDA compatibility runtime header -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Aggregating header for the CUDA compatibility mode.  Included on both the
// host and the device pass so that the two sides see identical declarations.
//
//===----------------------------------------------------------------------===//

#ifndef __CUDA_COMPAT_RUNTIME_H__
#define __CUDA_COMPAT_RUNTIME_H__

// Provides __host__/__device__/__global__ and friends without pulling in the
// HIP or CUDA vendor headers.
#include <__clang_gpu_runtime_wrapper.h>

#include <cuda_runtime_api.h>
#include <device_launch_parameters.h>
#include <vector_types.h>

#endif // __CUDA_COMPAT_RUNTIME_H__
