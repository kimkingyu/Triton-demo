# CUDA RMSNorm 本机验收

- 设备：RTX 5070 Ti；Ubuntu WSL2；PyTorch 2.14.1+cu130；CUDA 编译器 13.0.88。
- FX 捕获、独立 MLIR 优化及编译调度保持不变。受支持的 RMSNorm 单元从 FX 模型实际调用手写 CUDA kernel，其他算子仍走选定 DSL。
- 13 项集成测试通过：FP32/FP16、尾块、不同张量秩、非默认 stream、Triton/TileLang 路径及 BF16/非连续回退。相同的 `torch.compile` 调用接口在连续 → 非连续 → 连续时观察到 CUDA → Triton → CUDA，Dynamo 产生两个编译程序，第三次复用首个程序。各次与 PyTorch eager 对拍，测试同时核查了原内存计划和真实扩展产物。
- 原有 Triton / TileLang 归一化、SiLU、SwiGLU、FFN 回归：113 项通过。
- 结果：[Triton JSON](benchmarks/triton.json)、[TileLang JSON](benchmarks/tilelang.json)；带本机路径的原始测试 XML 不入仓库。

FP32 `RMSNorm → SiLU → residual add` 子图，表内是 CUDA Events 区间中位数（µs/次；含主机发射间隙，不是单 kernel 延迟）。同一后端仅替换 RMSNorm，首次编译和预热不计入，9 个交替批次，每批 50 次：

| 输入 | Triton | CUDA + Triton | TileLang | CUDA + TileLang |
| --- | ---: | ---: | ---: | ---: |
| 3 × 257 | 79.11 | 88.04 | 54.07 | 66.08 |
| 64 × 1024 | 88.43 | 100.40 | 71.84 | 72.28 |
| 128 × 4096 | 89.69 | 100.07 | 77.52 | 92.45 |

本轮未观察到稳定的子图加速；验收结论是接入、分派、回退与数值正确性，不是性能胜过 DSL。原 CUDA 学习项目的矩阵转置结果与上述 RMSNorm 实验无关。