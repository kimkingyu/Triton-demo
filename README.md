# MLIR / Triton / TileLang 静态推理子图编译器

面向 GPU 算子与 AI 编译器学习的**受限原型**：从 PyTorch 图导入自定义 MLIR，执行真实 C++ 图优化，再将同一份优化 schedule 分别生成 Triton 或 TileLang 程序并在 GPU 执行。不是完整大模型引擎，也不支持任意 PyTorch 模型。

```text
PyTorch FX / Dynamo
        ↓
TCG MLIR 方言、验证器、DCE 与三类融合 Pass
        ↓
同一优化后 schedule
        ├─ Triton → TTIR / TTGIR / LLVM IR / PTX / CUBIN
        └─ TileLang / TVM → TileLang IR / CUDA / 实际运行时产物
        ↓
真实 CUDA 执行，无 eager 计算回退
```

## 当前可以展示什么

- [C++ 方言与优化](compiler/tcg.cpp)、[ODS 定义](compiler/TCGOps.td)、[FX 导入](tensor_compiler/frontend.py)。
- [Triton 生成器](tensor_compiler/codegen.py) 与 [TileLang 生成器](tensor_compiler/tilelang_codegen.py) 都消费节点与编译单元，不按 workload 名字分派写死的 demo。
- [公共运行时](tensor_compiler/runtime.py) 与 [后端执行接口](tensor_compiler/execution.py)：显式后端选择、输入 guards、独立缓存身份、真实编译产物及 host 调度轨迹。
- GEMM epilogue、tiny MLP、RMSNorm、SwiGLU，以及权重显式传入的推理 FFN：
  `u = RMSNorm(x); y = x + (SiLU(u @ W_gate) * (u @ W_up)) @ W_down`。
- [可复现测评](tools/dual_backend_benchmark.py) 与 [标准库离线审计](tools/dual_backend_audit.py)：冻结源码/依赖、每精度三个串行新进程、保留原始样本与退化。
- [静态内存规划](tensor_compiler/memory_plan.py)：显式 `reuse_buffers=True`，仅复用一次调用内生命周期不重叠的内部临时缓冲区，保留可观察输出身份；[固定小图演示](tools/memory_planning_demo.py)区分逻辑物化、实际 runtime 分配和 allocator 峰值。

**相关上游报告（独立于本仓库）：** [PyTorch Inductor #203232](https://github.com/pytorch/pytorch/issues/203232)。复现了等价 RoPE 写法触发额外 GPU kernel 的现象，并用对照实验确认已有 GEMV 补丁不覆盖这一情形。

## 手写 CUDA RMSNorm（可选）

从同一个 `torch.compile` 入口运行 FX → MLIR → GPU 调度，支持把满足条件的 FP32/FP16 RMSNorm 单元交给手写 CUDA，其他算子仍由 Triton 或 TileLang 生成。BF16 等不适用输入走所选 DSL；TileLang 混合模式遇到非连续输入时，整个子图显式转到支持步长的 Triton，不做隐式拷贝或 eager 回退。默认不开启，原有用法不变。

```python
from tensor_compiler import make_backend

backend = make_backend(backend_target="triton", cuda_rmsnorm=True)
compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
```

启用方式、13 项集成测试、113 项原版回归和 RTX 5070 Ti 对照见 [CUDA RMSNorm 验收](CUDA_RMSNORM_VALIDATION.md)。本轮验证接入和数值正确性，没有观察到稳定的子图加速。已有 WSL/Linux 环境可运行 `bash tools/verify_cuda_rmsnorm.sh test`。

## 支持范围

| 项目 | Triton | TileLang |
| --- | --- | --- |
| 静态 CUDA 推理、rank 1–4 | 是 | 已实现子集 |
| add/sub/mul/div/neg/ReLU/exp/SiLU | 是 | 是 |
| 二维 FP16/BF16 GEMM 与合法 epilogue | 是，可选固定 preset / shape-v1 | 是，默认 32³，另有三个 preset / shape-v1 |
| 显式正 epsilon、最后维 RMSNorm | 是 | 是，独立编译单元 |
| 最后维 sum/amax 与分解 softmax | 是 | 首版不支持，明确报错 |
| 非连续输入 | 约定的非负 stride | 仅 canonical contiguous strides，拒绝隐式复制 |
| 扁平 tuple、多输出与约定别名 | 是 | 是 |
| `torch.compile(fullgraph=True)` | 约定子图 | 约定子图 |
| 训练、autocast、通用动态 shape、任意模块/索引 | 不支持 | 不支持 |

所有输入 Tensor 的 dtype/device 一致、`requires_grad=False`。声明域为有限输入，不保证任意溢出或所有特殊值。RMSNorm 内部以 FP32 完成归约和权重乘法，最后转换回输入 dtype；普通融合保留原图逐节点舍入。matmul 不隐式开启 TF32。TileLang 首版还限制单张量元素数不超过 `2³¹−1`；RMSNorm 末维上限 65536，但资源与架构限制仍可能使特定实例不可编译。

## 首发范围与证据边界

本仓库发布源码、测试、现有文档、第三方声明，以及经过筛选的 demo、统计汇总、历史审计结果和回归日志；不包含虚拟环境、本机环境链接、SDK、可重建缓存或完整原始实验归档。具体文件白名单见 [.gitignore](.gitignore)。未上传的历史材料在文档中标为“本地归档”，不是缺失文件的下载链接。

**已发布的汇总和审计记录不是完整复现数据包。** 完整 worker 原始样本、冻结源码和 IR/PTX/CUBIN 仍保留在本地；只克隆此仓库不能独立重算历史全量审计。历史 JSON 内的路径、哈希和数值原样保留，记录中的本机路径不是安装路径要求。要验证当前源码，请在自己的环境中生成新 cohort，不覆盖或改写旧证据。本次发布整理未重跑 GPU 测评，也未完成全新机器安装验证。

## 环境与复现

已使用的硬件是 RTX 5070 Ti / SM120 / Ubuntu WSL2。原 PyTorch `2.14.1+cu130`、Triton `3.8.0` 保持不变；实验环境增加 TileLang `0.1.15` 与 Liger `0.8.5`。依赖分别记录在 [原环境锁文件](requirements.lock.txt) 和 [实验环境锁文件](requirements.tilelang.lock.txt)。

**不要用 Windows Python 跑本项目，也不要复制作者本机的环境链接。** 新环境需要 Linux / Ubuntu WSL2、可用的 NVIDIA CUDA 驱动、Python 3.12（含 venv 和开发头文件）、g++、CMake、Ninja，以及独立的 MLIR/LLVM 20 开发工具。当前 [CMake 配置](compiler/CMakeLists.txt) 查找 `/usr/lib/llvm-20`；系统 MLIR20 与 Triton 内部 LLVM 通过独立进程和文件交互，不混链接。

在 WSL 的克隆目录中，可按以下步骤创建自己的原环境（这会安装依赖，应由操作者明确执行）：

```bash
python3.12 -m venv .venv-wsl
.venv-wsl/bin/python -m pip install \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  -r requirements.lock.txt
.venv-wsl/bin/python -m pip check
bash run.sh python -c "from tensor_compiler.toolchain import ensure_tool; print(ensure_tool())"
```

锁文件记录的是已验证环境，并非跨机器安装成功保证；未提供系统工具链安装器。缺少 MLIR20、Python 开发头或兼容驱动时，先按本机发行版准备它们，不要尝试把 MLIR20 插件加载进 Triton。完成原环境后，在同一 WSL 项目根目录执行：

```bash
# 仅安装到新的 .venv-wsl-tilelang；不修改原 .venv-wsl 或系统 Python。
bash run.sh python tools/setup_tilelang_environment.py --locked
export KERNEL_LAB_PYTHON="$PWD/.venv-wsl-tilelang/bin/python"

# 原套件与显式可选后端套件；缺少 TileLang 时后者失败，不用 skip 冒充完成。
KERNEL_LAB_JUNIT_XML="$PWD/results/tilelang_upgrade/check-$(date -u +%Y%m%dT%H%M%S).xml" bash run.sh test -q
bash run.sh test-tilelang -q

# 图、Pass 前后 IR、两后端生成代码、真实执行与 fullgraph 检查。
bash run.sh python tools/dual_backend_demo.py --dtype float16

# 每个 dtype 三个串行新进程；分别创建新 cohort，不覆盖历史结果。
bash run.sh python tools/compiler_benchmark.py --suite dual
bash run.sh python tools/compiler_benchmark.py --suite dual-stages

# 将实际生成的 cohort 路径作为最后一个参数。
bash run.sh python tools/compiler_audit.py --suite dual results/dual_backend_benchmark/实际cohort目录
```

`dual` 包括固定的 GEMM、MLP、FFN、RMSNorm 和 SwiGLU。`dual-stages` 使用预注册的训练/保留形状，分别在两个后端测试 stages=1/2；不是自动搜索或只挑选赢家。

### 最小 API

```python
import torch
from tensor_compiler import compile_program, make_backend
from tensor_compiler.workloads import matmul_relu

x = torch.randn(37, 257, device="cuda", dtype=torch.float16) * 0.1
w = torch.randn(257, 193, device="cuda", dtype=torch.float16) * 0.1
b = torch.randn(193, device="cuda", dtype=torch.float16) * 0.1
with torch.no_grad():
    program = compile_program(matmul_relu, (x, w, b), backend_target="tilelang")
    torch.testing.assert_close(program(x, w, b), matmul_relu(x, w, b), rtol=2e-3, atol=2e-3)
    compiled = torch.compile(matmul_relu, backend=make_backend(backend_target="tilelang"),
                             fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled(x, w, b), matmul_relu(x, w, b), rtol=2e-3, atol=2e-3)
```

默认仍为 `backend_target="triton"`，GEMM 默认 `legacy`（32³）。后端选项支持 `num_stages=1..3` 和显式 `gemm_config="legacy|balanced|wide|deep|shape"`，均纳入缓存身份；未支持图不切换后端，不调用原函数执行。

[形状调度模块](tensor_compiler/gemm_schedule.py) 中 balanced=64×64×32、wide=64×128×32、deep=64³。shape-v1 是预先固定的可解释规则，不是学习型 cost model，不保证更快；实际选择及理由在 `program.compilation["gemm_plan"]` 和导出单元中可见。

```python
program = compile_program(
    matmul_relu, (x, w, b), backend_target="tilelang",
    backend_options={"gemm_config": "shape", "num_stages": 2},
)
print(program.compilation["gemm_plan"])
```

上面的不规则形状示例会由 shape-v1 选择 legacy，这不是切换后端或 eager 回退。

## 静态临时缓冲区复用（显式启用）

[规划器](tensor_compiler/memory_plan.py) 在优化后的 unit 边界计算内部物化值的生命周期，再由 [运行时](tensor_compiler/runtime.py) 在**一次调用内**复用相同 shape/dtype/device 的 contiguous 缓冲区。默认 `reuse_buffers=False`；Triton 和 TileLang 使用同一规划规则，`make_backend(reuse_buffers=True)` 也可透传给 `torch.compile`。

```python
def chain(x):
    a = x + 1.0
    b = a * 0.5
    c = torch.relu(b)
    return c + 0.25

x = torch.randn(3, 17, device="cuda", dtype=torch.float32)
program = compile_program(chain, (x,), fusion=False, reuse_buffers=True)
y = program(x)
print(program.materialized_tensor_count)  # 4：逻辑物化值数量不变
print(program.planned_allocation_count)   # 3：静态 slot 数量
print(program.last_allocation_count)      # 3：本次 runtime torch.empty 次数
print(program.memory_plan)                # 可独立读取的计划副本
```

- 只有 `旧值最后使用的 unit < 新值生产的 unit` 才能复用；同一 kernel 的输入和输出不能因此原地重叠，同一 unit 的多个输出也不共享 slot。
- 输入与所有最终输出不入复用池。重复输出 ID 仍返回同一对象，不同输出及不同调用的输出保持独立；不在 program/cache 中保存临时 Tensor。
- 缓存身份包含开关与 `static-buffer-v1` 版本；导出增加 `memory_plan.json`，加载及调用前检查 generated 参数绑定，不因不一致而静默回退。
- `materialized_bytes` 仍是逻辑物化字节；`planned_allocation_bytes` 是 slot 字节之和，`last_allocation_count` 不是 `cudaMalloc` 次数。这些量都不是 DRAM 流量、总设备显存或端到端加速。
- 不是跨调用内存池、通用别名分析、任意 shape 的 storage 重解释或并发服务。仅复用一个调用内的内部存储；诊断计数器仍不是线程安全接口。

本轮固定 FP32、256×1024、fusion=False 小图中，两个后端都观察到 runtime 分配 **4→3**、PyTorch allocator 增量峰值 **4 MiB→3 MiB**，kernel 数和逻辑物化量不变；不推广成模型总显存或速度收益。定向验证保留了 TileLang 组合运行及既有优化器调用的超时记录、后续通过的独立复核；没有重跑全量回归，也没有将异常隐藏为跳过。

小型演示只验证固定图的数值、分配和 PyTorch allocator 增量峰值，不做性能排名，也不覆盖历史结果：

```bash
bash run.sh python tools/memory_planning_demo.py --backend triton
KERNEL_LAB_PYTHON="$PWD/.venv-wsl-tilelang/bin/python" \
  bash run.sh python tools/memory_planning_demo.py --backend tilelang
```

原始结果写入新的 `results/memory_planning/<UTC+uuid>/demo.json`，继续默认留本地，不在首发白名单中。学习过程和本轮实际验证范围见 [学习手册第 25 章](学习手册.md#25-静态内存规划从最后使用到单次调用复用)。

## 有界稳定性与新调度实验

新入口与结果见 [深化验证报告](深化验证报告.md)。先验证 A/A，再允许配置对照；完整性、数值正确、时间稳定性三个状态分开记录。

```bash
# 仅看预注册矩阵和预算，不执行GPU。
bash run.sh python tools/deepening_benchmark.py --mode schedule --describe
bash run.sh python tools/deepening_benchmark.py --mode stability --profile base
# 仅基础轮完整但质量未通过时允许预定增强轮。
bash run.sh python tools/deepening_benchmark.py --mode stability --profile extended --previous 实际基础轮目录
# 只有同源码/依赖的稳定gate通过后允许；总45分钟、单worker20分钟上限。
bash run.sh python tools/deepening_benchmark.py --mode schedule --gate 实际通过轮目录
/usr/bin/python3 tools/deepening_audit.py 实际cohort目录
```

本轮增强协议的48组控制已全部达标；调度全矩阵触发单worker预算截停，**没有形成完整三进程性能排名**。新配置已通过正确性测试，但不据部分检查点宣布加速。

2026-10-24 深化阶段的 [候选完整回归](results/deepening_upgrade/regression_candidate_20261024T191730_384603Z.log)：**1264 主测试＋33 subtest**；[原环境默认回归](results/deepening_upgrade/regression_original_20261024T191730_384603Z.log)：**1041 主测试＋33 subtest**，均通过。这些是当时版本的历史全量记录，不冒充新增内存规划之后的全量回归。原依赖环境保留不变。

## 证据与结果口径

首版历史结论和数据入口见 [优化验证报告](优化验证报告.md)。主测（720 条记录、64,800 样本）与 stages 单变量实验（96 条记录、8,640 样本）均已完成各精度三进程复测并通过离线审计。**负对照仍显示明显波动，不能把小差别当成稳定收益；较大 FFN 仍慢于本轮 Inductor。**

- 升级前源码与回归快照（本地归档：`results/tilelang_upgrade/baseline_20261022T190730_387800Z/source_manifest.json`）：654 项测试、17 项 subtest 的原环境基线。
- [首版候选环境完整集成回归](results/tilelang_upgrade/candidate_regression_final_03.log)：931 项测试、25 项 subtest，含 [CUDA 预检](results/tilelang_upgrade/candidate_regression_final_03_preflight.json)。此前一次 GPU 不可见的失败日志（本地归档：`results/tilelang_upgrade/candidate_regression_final_02.log`）保留，不计作通过。
- [首版原环境默认套件](results/tilelang_upgrade/original_regression_final_01.log)：844 项测试、25 项 subtest；原环境仍未安装 TileLang。[候选环境最终协议测试](results/tilelang_upgrade/candidate_protocol_final_01.log)：38 项测试、25 项 subtest。
- 首版 Nsight 权限预检（本地归档：`results/nsight_preflight/20261022T202223_839728Z_2143d0cb/preflight.json`）：当时计数器访问被拒绝。本次深化未重新验证该权限，也未采得硬件计数器或修改驱动/权限设置。
- [独立 TileLang GPU 冒烟](results/tilelang_upgrade/smoke_codegen_final_06.json)：加法、FP16/BF16 GEMM，显式输出、非默认 stream、捕获后改变输入再重放。
- [真实双后端 demo](results/dual_backend_demo/20261023T095833_117686Z_085b1be4/demo.json)：两后端的 GEMM epilogue 均为 3→1、FFN 均为 7→4 个调度单元，eager/fullgraph 数值检查通过；不是耗时提升百分比。
- [原算子与旧测试保留核验](results/tilelang_upgrade/baseline_integrity_final.json)：原 20 个来源文件无变化，原用例身份全部保留。
- [首轮测评中断记录](results/tilelang_upgrade/interruption_20261023.json)：主机关机造成第二个进程中断，不作为完整三进程结果，旧记录未改写。
- 失败工具链记录（本地归档：`results/tilelang_upgrade/smoke_codegen_05.json`）：未锁定的 NVVM 13.4 与 NVCC/PTXAS 13.0 导致 PTX 版本冲突；现已在独立环境锁定 CRT/NVVM 13.0.88。
- [审计与 CUDA 依赖清单回归](results/tilelang_upgrade/dual_cuda_inventory_20261022_worker06.log)。

测评分别保存 Graph GPU 区间、非 Graph CUDA events、同步 host 墙钟、冷编译/首次执行、热缓存查找与 PyTorch allocator 增量峰值。**Graph 均摊时间不是请求延迟；逻辑物化字节与 PyTorch allocator 峰值都不是实测 DRAM 流量。** TileLang 无法导出的 PTX、寄存器或 spill 字段明确留空，不另编译一个二进制充当执行证据。结果不能推广为“TileLang 普遍比 Triton 快”或“全面超过 Inductor”。

## 开源来源与自己的工作

完整的仓库、版本、commit、原文件、用途和贡献边界见 [来源清单](third_party_sources.json)；保留 [Triton 原许可](third_party/notices/triton-LICENSE.txt)、[TileLang 原许可](third_party/notices/tilelang-LICENSE.txt) 与 [Liger 原许可](third_party/notices/Liger-Kernel-LICENSE.txt)。Triton 教程阅读提交与安装版本分别记录，不把二者当成同一个来源版本。

- TileLang/TVM、Triton、通用 tiling/pipeline 和官方示例是上游工作。
- 本地工作是受限图语义、TCG 方言与融合、schedule 驱动的两后端发射、执行/缓存适配、测试及复测审计。
- Liger 的适用前向作为外部基线调用，不冒充自研。
- vLLM 仅是二期分页 KV 的设计参考；当前**没有**实现 PagedAttention、接入 vLLM 或完成完整大模型服务。

### 项目许可状态

作者暂未为自有代码选择或添加项目级开源许可证。公开可见不代表已授予自有代码的开源使用许可；第三方文件继续适用其原有许可和声明。不要把保留的第三方 MIT/BSD 文本理解成本仓库所有代码的许可证。

不要把环境、缓存或未审查的全部结果目录直接提交。运行本项目的 demo 和测评不会自动提交、推送或发起上游 PR。
