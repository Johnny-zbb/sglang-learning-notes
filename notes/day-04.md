# Day 04 · mini-SGLang：推理引擎长什么样

日期：2026-12-22

课程：[Zero-to-SGLang Part II 第 1 章](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part2/第1章_mini-sglang：推理引擎长什么样.md)

> 本次是架构课程阅读和知识梳理，不是 mini-SGLang 代码部署或性能实测。结合前几天运行 SGLang / Qwen3-0.6B 的经验理解各模块，不把已知实验现象冒充本章的新实验。

## 1. 模型调用不等于推理引擎

最简单的自回归循环是：Tokenize → 模型前向 → 对最后位置的 logits 采样 → 追加新 token → 重复。若每轮把全部历史 token 再送入模型，会重复计算历史部分；KV Cache 能保存过去 token 的 K/V，减少重复工作。

但即使加入 KV Cache，这个循环仍不能直接成为多用户推理服务：没有请求队列、生命周期、批次调度、缓存回收、取消/错误处理和流式输出。

我用一句话区分：

- **模型**：实现 Transformer 层、Attention / FFN 等前向计算，产生 logits。
- **推理引擎**：决定给谁算、什么时候算、一次算哪些 token、如何保存中间状态、如何返回结果。

引擎的四类职责：**输入输出**（tokenizer、detokenizer、streaming）、**请求编排**（请求状态/停止条件）、**计算调度**（prefill/decode、batch）、**状态和内存**（KV Cache 分配/复用/释放）。采样器在 logits 基础上产生 token，也是生成执行链路的一部分。

## 2. 先掌握两张架构图

### 逻辑职责视图

```mermaid
flowchart TD
  A["接口层：API Server / Tokenizer / Detokenizer"] --> B["编排层：Req / Scheduler / Batch"]
  B --> C["执行层：Model Runner / Sampler"]
  C <--> D["状态与内存层：KV Cache Pool / Attention Backend"]
  C --> B
  B --> A
```

这是为了理解分工而画的**逻辑分层**，不代表一定有四个进程。官方 mini-SGLang 则包含 API Server、Tokenizer Worker、Scheduler Worker、Engine 和 Detokenizer Worker 等运行角色，不同模块通过消息与运行环境协作。

### 请求的主链路

```mermaid
flowchart LR
  A["HTTP 请求"] --> B["Tokenizer"]
  B --> C["Req / 等待队列"]
  C --> D["Scheduler 组成 Batch"]
  D --> E["Engine / Model Runner"]
  E --> F["Sampler"]
  F --> G{"停止条件？"}
  G -->|否| D
  G -->|是| H["Detokenizer / 输出"]
  E <--> K[("KV Cache")]
```

注意：流程图是概念化示意，不是对源码中消息/进程调用顺序的逐行还原。流式场景下也可以在生成过程中逐步输出，并非只能等停止后解码。

## 3. 控制路径与数据路径

- **控制路径**：请求到达、等待、加入/退出 batch、选择 Prefill 或 Decode、结束/中止、资源回收。核心问题是「本轮算谁」。
- **数据路径**：token IDs、position、Attention metadata、logits、KV Cache 读写。核心问题是「用什么数据算」。

这个区分对后续分析性能很实用：排队造成的 TTFT 增长偏调度问题；KV Cache 读取量、计算和 kernel 执行影响计算阶段时间。两条路径相互影响，不能把所有延迟都归因于 GPU 算力。

## 4. 请求生命周期

```text
WAITING → PREFILL → DECODE → FINISHED
     \         \         \
      └─────────┴─────────→ ABORTED（取消/超时/异常）
```

- `WAITING`：已接收但还没计算。
- `PREFILL`：处理输入及需要扩展的上下文，建立/更新 KV Cache；通常由最后位置的 logits 采样出首个 token。
- `DECODE`：利用历史 KV Cache，逐步处理新 token 并采样后续 token。
- `FINISHED`：达到 EOS（若未忽略）或长度/其他正常停止条件。
- `ABORTED`：用户取消、超时、异常等。

这些名称属于**课程教学状态机**，不应误认为源代码一定有同名枚举。请求结束后还必须考虑缓存句柄释放或可复用前缀的保留策略。

## 5. 四个关键对象：SamplingParams、Req、Batch、Context

| 对象 | 管理范围 | 主要内容 | 核心意义 |
| --- | --- | --- | --- |
| `SamplingParams` | 一次请求的生成策略 | temperature、top_k、top_p、max_new_tokens、EOS 策略等 | 将采样配置从控制逻辑中拆开 |
| `Req` | 单个请求 | token IDs、长度、已缓存长度、请求 ID、采样参数、cache handle | 保存跨多个调度轮次的请求状态 |
| `Batch` | **本轮**一起执行的多个请求 | Req 列表、本轮 input_ids、positions、padding、输出位置、phase 与 Attention metadata | 把调度决策转换为模型可执行的输入 |
| `Context` | 一次前向执行的共享上下文 | 当前 Batch、Attention Backend、KV Cache Pool 等 | 为执行路径提供共享依赖，而非某个请求的私有状态 |

可以将关系记作：

```text
Context
 ├─ Attention Backend
 ├─ KV Cache Pool
 └─ 当前 Batch
     ├─ Req A ─ SamplingParams + Cache Handle
     └─ Req B ─ SamplingParams + Cache Handle
```

### 一个特别重要的长度差异

`Req` 的**当前序列长度**不等于**已缓存长度**。

```text
extend_len = 当前序列长度 - 已缓存长度
```

例如当前请求有 120 个 token，但可复用的历史 KV 只覆盖 100 个 token，本轮还需要扩展 20 个 token，而不是重新计算 120 个。这个差异贯穿增量 Prefill、前缀命中和缓存复用。

同一个 `Req` 可以在多个轮次反复进入不同 `Batch`；因此 **Req 是持续存在的请求状态，Batch 是一轮执行的组织单元**。这个区别是理解 Continuous Batching 的关键。

## 6. 从源码目录找问题

课程指定参考基线为 mini-SGLang 2026-09-16 提交 `9a91cfafe754aa85daee49998176275667eb58f2`，入口在 `python/minisgl/`，主要定位如下：

| 想理解的问题 | 优先阅读 |
| --- | --- |
| Req / Batch / Context 定义 | `core.py` |
| 入队、批次编排、调度 | `scheduler/` |
| 模型执行、采样、单 TP worker | `engine/` |
| KV Cache 池与句柄、缓存实现 | `kvcache/` |
| API、启动和配置 | `server/` |
| 编码和流式解码 | `tokenizer/` |
| Attention 后端 / kernel | `attention/`、`kernel/` |
| 模型、层与分布式 | `models/`、`layers/`、`distributed/` |
| 进程间消息 | `message/` |

源码索引依据课程给出的固定参考版本，不能直接推断当前 main 完全相同。

## 7. 为什么 Part II 要按这个顺序学

1. **请求路径 → 正确生成**：先确认 token 从哪里进入、怎样输出，建立可验证的基线。
2. **KV Cache**：消除 Decode 重复计算历史 token 的问题。
3. **HTTP / Streaming**：从本地函数调用升级为可服务客户端的接口。
4. **Continuous Batching**：让不同长度的请求动态进入/离开执行批次，提高资源利用率。
5. **Paged KV Cache**：解决可变长度缓存的分配、碎片及容量问题。
6. **RadixAttention / Prefix Caching**：多个请求共享相同前缀，减少重复 Prefill。
7. **Tensor Parallelism**：跨卡分摊模型/计算，讨论通信与扩展收益。
8. **Speculative Decoding**：针对逐 token 串行依赖，尝试用草稿预测与验证提升生成速度。

优化顺序有因果关系：如果连单请求输出是否正确都不能验证，就很难定位后面加入调度、缓存复用时的正确性问题。

## 8. 课后测试题参考答案

**Q1. 为什么 `model(input_ids)` 不是完整推理引擎？**  
它只表达前向计算；还缺少请求生命周期、采样循环、批次调度、KV 管理、IO、异常与取消。

**Q2. 模型与引擎各负责什么？**  
模型负责线性投影/Attention/FFN 等计算并输出 logits；引擎负责 tokenization、请求/批次调度、缓存和采样及响应。模型与运行时优化之间有接口边界，也会相互配合。

**Q3. Req、Batch、Context 的关系？**  
Req 是单个请求跨轮次保存的状态；Batch 是本轮被调度的 Req 集合及计算元数据；Context 提供本轮模型前向要用的共享执行依赖。

**Q4. FINISHED 与 ABORTED 区别？**  
前者通常是满足正常停止条件，后者是取消/超时/异常等非正常结束；两者均需适当清理资源。

**Q5. 为什么分开控制路径和数据路径？**  
前者决定调度与状态变迁，后者搬运/计算 token、logits、KV；分开后能够区分等待时间和实际模型运行开销。

**Q6. 为什么先单请求再缓存、服务、连续批处理？**  
先建立最小正确性基线，再逐次消除重复计算、开放服务接口、处理并发；反过来同时加入多项机制会让故障归因困难。

**Q7. engine / scheduler / kvcache / server / tokenizer 各做什么？**  
依次是模型执行与采样、调度和批次、KV 内存管理、API 与启动、文本和 token 的双向转换。

## 9. 我的理解与下一步

结合前面的 SGLang 性能实验：当并发数改变时，真正变化的不只是「有多少用户同时发请求」，还包括调度器组织的活跃 batch、每轮计算输入和缓存占用。因此不能仅凭吞吐上升/下降断言 CUDA Graph 是否有效；应把调度层与执行层指标联合观察。

**本章最重要的收获**：LLM 推理从“模型不断生成下一个 token”，变为“系统对很多个 Req 周期性地选择 Batch、执行模型、更新 KV 状态并持续返回结果”。以后阅读优化技术，都先问它改的是控制路径、数据路径还是缓存管理。

下一章计划沿真实代码追踪一条完整请求链路，并画出 API Server → Tokenizer → Scheduler → Engine → Detokenizer 的实际调用关系。待验证项：源码中 `Req.extend_len` 计算位置、Batch 的 phase 构造方式、完成/中止后的 cache handle 处理，以及最小服务链路。

**验证范围说明**：本次完成课程文档学习及课后题参考答案整理，未实际运行 mini-SGLang、未执行新 benchmark；后续需要独立源码追踪与本机实验验证。笔记由 AI 辅助整理。
