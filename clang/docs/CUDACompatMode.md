# CUDA 兼容编译模式（M0 设计）

> 状态：草稿（M0 决策记录，随实现更新）
> 目标读者：编译器前端 / 驱动 / device-libs / 运行时 shim 的实现者与 review 者

## 1. 目标

为 clang 增加一个 CUDA 兼容编译模式，使用户可以直接用 nvcc 风格的命令行编译
`.cu` 源码，产出的可执行文件在 ROCm 上运行。该模式：

- **不依赖 NVIDIA CUDA Toolkit**，不探测 `CUDA_HOME`，不使用 SDK 头文件；
- **不依赖 HIP 头文件与 HIP 方言**，不暴露 `<hip/...>`，不定义 `__HIP*` 宏；
- 复用 clang 已有的 GPU offload 基础设施（host/device 两遍编译、`<<<>>>`
  语法、offload bundler），语言模式基于 HIP 模式修改；
- 代码生成仍走 LLVM AMDGPU 后端，设备库走 ROCm device-libs。

### 非目标（本组件之外）

- `libcudart` / `libcuda` 运行时 shim（host 侧 `cudaMalloc` 等的实现）；
- PTX 内联汇编翻译器、NVVM/PTX JIT 入口；
- CCCL（libcu++ / Thrust / CUB）的移植与补丁维护；
- nvcc 命令行 shim：把用户构建系统里的 `nvcc -arch=sm_xx -O3 ...` 翻译成
  clang 命令行（`-fcuda-compat --offload-arch=gfxNNNN ...`）。它只做命令行
  翻译与参数映射（`-Xcompiler`、`-rdc`、`-gencode` 等），不参与编译本身；
  本模式必须先用 clang 原生参数就能工作，shim 是独立交付物。
- clang-linker-wrapper 的打包逻辑：把 device 侧产出的 code object 与 host
  目标文件打包成可执行文件或 `.so`，并生成让运行时能找到并注册 device 代码
  的代码。现有 HIP 链路已经用 clang-linker-wrapper + lld 做这件事，兼容模式
  默认复用；只有当运行时 shim 要求 CUDA 自己的注册 ABI
  （`__cudaRegisterFatBinary` 等）时，才需要改动这段打包逻辑。

这些组件与本模式通过“同名符号 + 兼容头文件”对接，见第 7 节。

## 2. 与 HIP 模式的关系

兼容模式 = HIP 语言模式 + 关闭 HIP 的默认头文件/宏行为 + 换一套头文件与设备库。

| 行为 | HIP 模式 | 兼容模式 |
|---|---|---|
| ROCm include 目录 | 自动 `-idirafter <rocm>/include` | **不加**（默认 `-nogpuinc`） |
| 预包含入口 | `__clang_hip_runtime_wrapper.h` | `__clang_cuda_compat_runtime_wrapper.h` |
| `cuda_wrappers/`（`<cmath>`、`<new>` 设备端包装） | 加入 | 加入（不变） |
| `__HIP__`、`__HIPCC__`、`__HIP_DEVICE_COMPILE__` | 定义 | **不定义** |
| 设备库 | `hip.bc` + OCML/OCKL/oclc | `libdevice-compat.bc` + OCML/OCKL/oclc |
| 语言方言 | HIP | HIP（同一套内建、`<<<>>>`、kernel 属性） |

## 3. 驱动行为

新增选项（名称待定，下文用 `-fcuda-compat` 代指）：

1. 打开后使能 HIP offload 流程（与 `-x hip` 相同的 host/device 拆分）。
2. 默认追加 `-nogpuinc`（即 `-no-offload-inc`）。用户显式给出 `-nogpuinc` 时行为不变。
3. 追加 `-internal-isystem <resource-dir>/include/cuda_compat`，必须排在所有
   用户 `-I` 与系统目录之前，保证 `<cuda_runtime.h>`、`<cuda.h>` 解析到我们的版本。
4. 追加 `-include __clang_cuda_compat_runtime_wrapper.h`，**host 与 device 两遍都加**，
   保证两侧声明一致（`cudaMalloc`、`dim3`、`__global__` 函数签名）。
5. 不调用 `CudaInstallationDetector`，不注入任何 CUDA SDK 路径；兼容模式下
   用户同时给 `-I<SDK>/include` 时以用户路径为准，但不主动探测。
6. 设备库：去掉 `hip.bc`，改为 `libdevice-compat.bc`，顺序见第 5 节。
7. 语义开关映射：
   | nvcc | 兼容模式 |
   |---|---|
   | `-ftz=true` | `-fgpu-flush-denormals-to-zero` |
   | `-use_fast_math` | `-ffast-math`（映射到 `__oclc_unsafe_math_opt`） |
   | `-prec-sqrt=false` | `-fno-math-errno` 之外的近似 sqrt（待定，当前 device-libs 无 `__oclc_correctly_rounded_sqrt32`） |

> 注：图 3 提到的 `oclc_daz_opt_on/off`、`correctly_rounded_sqrt_*` 在当前
> device-libs 中已不存在；DAZ 由函数属性决定，不能再按“开关库”设计。

## 4. 预定义宏

| 宏 | HIP 模式 | 兼容模式 | 说明 |
|---|---|---|---|
| `__CUDACC__` | 不定义 | host/device 都定义 | 兼容头用它判断“处于 CUDA 编译” |
| `__CUDA__` | 不定义（仅在非 HIP 的 CUDA 模式定义） | 定义 | CCCL 与 `nv/target` 靠它识别 clang CUDA |
| `__CUDA_ARCH__` | 不定义 | **仅 device 遍**定义 | 取值见下表 |
| `__CUDACC_VER_MAJOR__/MINOR__/PATCH__` | 无 | `12/8/0` | 与 CUDA 12.8 对齐 |
| `CUDA_VERSION` | 无 | `12080`（由兼容 `cuda.h` 提供） | 不在编译器内定义 |
| `__HIP__`/`__HIPCC__`/`__HIP_DEVICE_COMPILE__` | 定义 | **不定义** | 防止 CUB/CUTLASS 走 HIP 分支 |
| `__NVCC__` | 不定义 | 不定义 | CCCL 据此走 clang 分支 |

### `__CUDA_ARCH__` 取值

| 目标 | 取值 | 依据 |
|---|---|---|
| gfx1201 | 860 | wave32、有 WMMA、无 cluster/async-LDS 拷贝，能力接近 Ampere 消费级 |
| gfx1250 | 900 | wave32、有 cluster、async load/store to LDS、GEMM 指令，能力接近 Hopper |

**决策（M0）**：默认按上表执行。含义是：兼容模式下 device 编译普遍按这张表
定义 `__CUDA_ARCH__`，host 编译不定义。这个值不改变后端代码生成（AMDGPU 后端
不读它），只影响源码里的 `#if __CUDA_ARCH__` 分支——即用户代码和 CCCL 选哪条路径。

**“先按”的含义**：这是初始默认值，不是最终结论。审计（见下）只产出“例外清单”，
例如某个 CCCL gate 在 AMD 上没有对应能力时，通过 CCCL 补丁或更细的开关关闭该
gate，而不是整体改小数值；需要调整时只改这张表，不动其他设计。

**待审计**：取值会决定 CCCL 走哪条代码路径，需要按“随编译器发布的 CCCL 版本”
逐条核对 `__CUDA_ARCH__` 比较点和 AMDGPU 的实际能力（例如 `cp.async` 在 sm_80+
启用，但 gfx1201 没有对应指令；TMA 在 sm_90+ 启用，AMD 侧没有 TMA）。审计结论
与例外清单补充在本节。

## 5. 设备库

### 5.1 命名

设备函数统一使用 `__jm_` 前缀，与 `llvm.amdgcn.jm.*` 保持同一套命名：

```
__jm_popc / __jm_clz / __jm_umulhi / __jm_sinf / __jm_tid_x ...
```

不使用 `__nv_*`。若 CCCL 内部直接引用 `__nv_*`，在 CCCL 补丁里改到 `__jm_*`，
不在兼容库里提供 `__nv_*` 别名。

### 5.2 构建

新目录 `amd/device-libs/libdevice-compat/`：

- 单文件 `src/libdevice-compat.cl`，OpenCL C 方言；
- 实现 `__jm_*`，内部直接调用 clang builtin / OCML / OCKL：
  - `__jm_popc(x)` → `__builtin_popcount(x)`
  - `__jm_sinf(x)` → `__ocml_sin_f32(x)`
  - `__jm_tid_x()` → `__ockl_get_local_id(0)`
- 以 `opencl_bc_lib` 构建成 `libdevice-compat.bc`，用 `-fdenormal-fp-math=dynamic`
  构建，使 DAZ 行为继承调用方。

### 5.3 链接顺序

```
-mlink-builtin-bitcode libdevice-compat.bc   # 用户代码引用 __jm_*
-mlink-builtin-bitcode ocml.bc               # libdevice-compat 引用 __ocml_*
-mlink-builtin-bitcode ockl.bc               # 引用 __ockl_*
-mlink-builtin-bitcode oclc_*.bc             # 控制常量
```

在 `AMDGPUToolChain::getDeviceLibs` 的 HIP 分支里，把 `hip.bc` 替换为
`libdevice-compat.bc` 并置于 OCML 之前。

## 6. 前端语义

| CUDA 表面 | 实现 |
|---|---|
| `threadIdx` / `blockIdx` / `blockDim` / `gridDim` | 空结构体 + `__declspec(property)` 取值器，直接展开到 `__gpu_*` 内建；**不声明 extern，也不定义带存储的变量**（C++14 可用，IR 中无全局变量） |
| `warpSize` | 空结构体的 `operator int()`，返回 `__builtin_amdgcn_wavefrontsize()`；用户不得 `-D` |
| `__popc` / `__clz` / `__brev` 等 | `__device__ inline int __popc(unsigned x) { return __jm_popc(x); }`，**不用对象宏改名** |
| 数学函数（`__sinf` 等） | 兼容头映射到 `__jm_*`，语义按 CUDA libdevice |
| `wmma` | 落到 `llvm.amdgcn.jm.*`（另一组件实现） |
| `__shfl_sync` / `__ballot_sync` / `__activemask` | 映射到 AMDGPU wave 内建，其中 `__shfl_sync` 的 width 语义需按 mask 计算 |
| 原子操作 | 映射到 AMDGPU 原子；CUDA 的 scope 语义按 `__threadfence*` 映射 |

头文件规则（来自 review 结论）：

- 一律 `#ifndef` include guard，不用 `#pragma once`；
- 全部带 LLVM 许可证头；
- 不重用 clang 内部头文件的 guard（如 `__CUDA_BUILTIN_VARS_H`）；
- `__CUDACC__` 判断代替 `__HIP_DEVICE_COMPILE__`；
- C++14 下必须可编译（避免依赖 C++17 的拷贝消除）；
- 不依赖 SDK 提供 `uint3`/`dim3`，`vector_types.h` 由我们提供并被直接包含。

## 7. 与运行时的边界

- host 侧 `cuda*` 函数只在 `cuda_runtime_api.h` 中以 `extern "C"` 声明，
  枚举值、结构体布局与 CUDA 12.8 一致，链接到 `libcudart.so.12`（shim 实现）；
- 兼容头不定义任何 host 侧 `cuda*` 函数体；
- device 侧不引用 `hip*` 符号，`libdevice-compat.bc` 只引用 `__ocml_*`/`__ockl_*`/`__oclc_*`。

## 8. 测试计划

1. lit：兼容头语义（Sema）与生成 IR（CodeGen）测试；
2. `libdevice-compat.bc` 的 IR 检查：对外符号仅为 `__jm_*`，引用仅为 `__ocml_*`/`__ockl_*`/`__oclc_*`；
3. 端到端：编译 `.cu`，在 gfx1201 / gfx1250 上跑数值对比（与 nvcc 参考比较）；
4. 驱动参数测试：`--###` 检查 include 路径顺序、预包含、设备库顺序；
5. 负向测试：兼容模式下 `#include <hip/...>` 必须失败，`__HIP__` 未定义。

## 9. 里程碑

| 里程碑 | 内容 | 验收 |
|---|---|---|
| M0 | 本设计文档 + 决策记录 | review 通过 |
| M1 | 兼容头最小集 + wrapper，能用现有 clang 手工编译 hello world | 不依赖 SDK/HIP 编过 |
| M2 | 前端语义：宏、内置变量、warpSize、诊断 | lit 测试 |
| M3 | `libdevice-compat.bc` + 设备库链接 | IR 检查 + 数值测试 |
| M4 | 驱动选项接线（`-fcuda-compat`） | 端到端编译 |
| M5 | 测试入库 + 文档 + review 意见回填 | `ninja check-clang` |

### M1 进展（已验证）

- 头文件骨架：`clang/lib/Headers/cuda_compat/` 下的 `vector_types.h`、
  `device_launch_parameters.h`、`cuda_runtime.h`、`cuda_runtime_api.h`、`cuda.h`、
  `__clang_cuda_compat_runtime_wrapper.h`。
- 设备端：`-x hip -nogpuinc --cuda-device-only -std=c++14` + 上述头文件可编译，
  `threadIdx`/`blockDim`/`warpSize` 全部内联为 `llvm.amdgcn.workitem.id.*` 与
  隐式参数，IR 中**没有** `threadIdx` 全局变量。
- host 端：可编译，但当前 HIP 语言模式仍发射 HIP 运行时 ABI 名字
  （`__hipPushCallConfiguration`、`__hipRegisterFatBinary`、`hipLaunchKernel`），
  兼容模式必须换成 CUDA 名字（见开放问题 5）。

## 10. 开放问题

1. `__CUDA_ARCH__` 映射的逐项审计（见 4.1），以及 gfx1250 上 sm_90 代码路径
   （cluster/TMA）的可用性；
2. CCCL 中直接引用 `__nv_*` 的位置清单，以及改到 `__jm_*` 的补丁范围；
3. `__shfl_sync` 的 width 参数在 wave32/wave64 上的精确语义；
4. 是否需要在兼容模式下禁用 `-fgpu-rdc`，以及离线编译 `-fno-gpu-rdc` 的默认值；
5. host 侧 ABI 名字：兼容模式目前复用 HIP 语言模式，会发射 `hipLaunchKernel`、
   `__hipPushCallConfiguration`、`__hipRegisterFatBinary` 等 HIP 运行时名字，
   需要在前端按兼容开关切到 CUDA 名字（`cudaLaunchKernel`、
   `__cudaPushCallConfiguration`、`__cudaRegisterFatBinary`），否则头文件里
   得放 HIP 名字的声明，违反“不暴露 HIP”。
