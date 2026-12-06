//===--- cuda.h - CUDA compatibility driver API header ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Version identification for the CUDA compatibility layer.  The compat mode
// implements the CUDA 12.8 surface; CUDA_VERSION and the __CUDACC_VER_*
// macros are kept in sync with that decision.
//
//===----------------------------------------------------------------------===//

#ifndef __CUDA_COMPAT_CUDA_H__
#define __CUDA_COMPAT_CUDA_H__

#define CUDA_VERSION 12080
#define CUDA_VERSION_MAJOR 12
#define CUDA_VERSION_MINOR 8

#include <cuda_runtime_api.h>

#endif // __CUDA_COMPAT_CUDA_H__
