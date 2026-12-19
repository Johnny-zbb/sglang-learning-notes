# Day 03 · GPU 入门：从硬件架构到推理性能

日期：2026-12-20

课程：[Zero-to-SGLang 第 3 章 GPU 入门](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part1/第3章_GPU入门.md)

## 1. CPU 和 GPU 的区别

CPU 更关注复杂控制流和单任务延迟，GPU 更关注大量同质计算的整体吞吐量。CPU 也支持多核和向量化，并非只能串行执行。Transformer 中的线性投影、Attention 和 FFN 都包含大量乘加运算，因此适合 GPU。

以 A100 为例，硬件层级为 GPC → TPC → SM → 计算单元。实际启用 108 个 SM，每个 SM 有 64 个 FP32 CUDA Core 和 4 个 Tensor Core，合计 6912 个 FP32 CUDA Core 和 432 个 Tensor Core。Tensor Core 专门加速矩阵乘加；A100 的 FP16 稠密峰值为 312 TFLOPS，满足 2:4 结构化稀疏条件时理论等效峰值可翻倍，但不意味着任意模型都能加速两倍。

## 2. GPU 如何执行程序

软件层级是 Grid → Block → Warp → Thread，与硬件层级不同。

- 一个 Block 在一个 SM 上执行，一个 SM 可以同时驻留多个 Block，具体受寄存器、共享内存等资源限制。
- NVIDIA 的一个 Warp 包含 32 个线程，采用 SIMT 执行模型。
- Warp 内线程走不同分支时，可能需要分别执行不同路径，降低有效并行度。
- 某个 Warp 等待数据时，调度器可以选择其他就绪 Warp，隐藏访存延迟。
- 相邻线程访问连续且适当对齐的地址，有利于合并内存事务。

例如 1024 个线程按每 Block 256 个线程组织，共 4 个 Block，每个 Block 有 8 个 Warp。这不意味着需要 1024 个物理核心同时执行。

## 3. GPU 内存层次

| 层级 | A100 示例容量 | 作用 |
| --- | --- | --- |
| 寄存器 | 256 KiB/SM | 线程私有的中间结果 |
| L1 / Shared Memory | 合计 192 KiB/SM | 缓存与 Block 内数据复用 |
| L2 | 40 MB | 跨 SM 共享的缓存 |
| Global Memory | 80 GB | 模型权重、KV Cache 等 |

越靠近计算单元的存储通常越快、容量越小。共享内存由程序显式使用，L1/L2 通常由硬件管理。矩阵分块（Tiling）可以把重复使用的数据加载到片上存储，减少显存访问。FlashAttention 的重要思想也是减少 Attention 中间结果在显存和片上存储之间的搬运。

## 4. 为什么 Prefill 和 Decode 的瓶颈不同

假设线性层权重为 d × d，输入为 N × d。矩阵乘法约需 2Nd² FLOPs，权重以 FP16 存储约需 2d² 字节。仅考虑权重流量时，算术强度约为 N FLOP/byte。

- Prefill：N 通常较大，多个输入 token 可以并行计算并复用权重，通常更容易发挥 Tensor Core 算力。
- Decode：单请求每步通常只有一个新 token，N=1 时权重复用较少，通常更容易受显存带宽限制。
- 批量 Decode：多个请求可以在同一步复用权重，计算形态更接近 GEMM。

Roofline 模型：实际算力上限 ≤ min(峰值算力, 显存带宽 × 算术强度)。上述算术强度只是简化估算，未计入激活、KV Cache 和其他数据流量；Prefill 和 Decode 的实际瓶颈仍取决于模型、批量大小、上下文长度及算子实现。

## 5. 与 Day 02 实验的联系

此前使用 RTX 5060 Ti 8GB 和 Qwen3-0.6B 进行并发实验，观察到并发增加可以提高总体生成吞吐量，但同一轮生成过程中吞吐量也可能逐渐下降。

现在可以从硬件角度解释这些现象：

1. 并发增加使多个请求有机会复用模型权重，提高算术强度和 GPU 利用率。
2. 随着上下文增长，KV Cache 占用和 Attention 读取量增加，可能使每步 Decode 的访存开销上升。
3. CUDA Graph 可以降低重复 kernel launch 的 CPU 调度开销，但不能消除显存带宽瓶颈。

这些是对既有实验现象的解释假设，并非新的性能实测结论。要确认原因，需要控制请求长度、活跃批量、CUDA Graph 配置，并结合 GPU profiling 数据。

## 6. 课后测试题参考答案

**题 1：LLM 推理有哪些阶段，为什么 GPU 适合推理？**

预处理将文本转换为 token IDs；Prefill 并行处理输入并建立 KV Cache，产生首个输出 token 所需的 logits；Decode 自回归地生成后续 token。GPU 的并行计算能力、矩阵乘加专用硬件、高显存带宽和成熟软件生态使其适合大规模推理，但 CPU 等设备也可以运行 LLM。

**题 2：CPU 和 GPU 的架构区别是什么？**

CPU 将较多资源用于控制逻辑、缓存和降低单任务延迟；GPU 将较多资源用于并行计算，通过大量驻留线程隐藏延迟。矩阵运算可分解为大量相似的乘加任务，因此适合 GPU。

**题 3：Prefill 和 Decode 在计算类型、瓶颈和优化上的区别？**

Prefill 通常以 GEMM 为主，更容易受计算能力限制，可以通过高效矩阵乘法、FlashAttention 等优化；低批量 Decode 通常以 GEMV 或小型 GEMM 为主，更容易受显存带宽限制，可以通过量化、GQA、KV Cache 管理和 Continuous Batching 等优化。KV Cache 避免重复计算历史 K/V，但本身也会占用显存和带宽。

## 7. 学习总结

本章最值得记住的不是 A100 有多少核心，而是 GPU 性能取决于计算和数据搬运之间的平衡。推理引擎优化的一个核心目标，就是让数据尽可能被复用，让计算单元尽可能少等待。

后续可以使用 nvidia-smi 和 Nsight Systems / Compute 对本地 SGLang 服务进行观察，进一步验证并发、上下文长度与性能瓶颈的关系。本次为课程阅读与既有实验复盘，未执行新的 GPU 实验；笔记及参考答案由 AI 辅助整理，仍需个人复习验证。
