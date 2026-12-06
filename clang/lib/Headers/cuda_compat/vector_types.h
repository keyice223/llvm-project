//===--- vector_types.h - CUDA compatibility vector types -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Minimal CUDA-compatible vector and launch-dimension types.  Layout matches
// CUDA 12.8: all members are 32-bit and the aggregates are passed by value.
//
//===----------------------------------------------------------------------===//

#ifndef __CUDA_COMPAT_VECTOR_TYPES_H__
#define __CUDA_COMPAT_VECTOR_TYPES_H__

struct uint3 {
  unsigned int x, y, z;
};

struct int3 {
  int x, y, z;
};

struct float3 {
  float x, y, z;
};

// CUDA's dim3 always has non-zero extents; the default constructor sets them
// to 1, which is what launch configuration code relies on.
struct dim3 {
  unsigned int x, y, z;

  __host__ __device__ dim3(unsigned int vx = 1, unsigned int vy = 1,
                           unsigned int vz = 1)
      : x(vx), y(vy), z(vz) {}

  __host__ __device__ operator uint3() const { return uint3{x, y, z}; }
};

__host__ __device__ inline uint3 make_uint3(unsigned int x, unsigned int y,
                                            unsigned int z) {
  return uint3{x, y, z};
}

__host__ __device__ inline dim3 make_dim3(unsigned int x, unsigned int y,
                                          unsigned int z) {
  return dim3(x, y, z);
}

#endif // __CUDA_COMPAT_VECTOR_TYPES_H__
