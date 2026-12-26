# Day 05 · 一个请求的旅程

日期：2026-12-26

课程：[第2章 一个请求的旅程](https://datawhalechina.github.io/zero-to-sglang/ch/part2/第2章_一个请求的旅程.html)

今天主要通过问答理解推理过程，没有实际运行新的实验，也还没有完成 mini-SGLang 源码走读。以下是个人理解，经 AI 辅助整理。

## 1. 模型文件和推理引擎

之前对模型文件和推理引擎之间的关系不太清楚。以 Qwen3-0.6B 为例：

| 文件 | 用途 |
| --- | --- |
| model.safetensors | 模型权重 |
| config.json | 模型结构配置 |
| generation_config.json | 默认生成参数 |
| tokenizer.json / tokenizer_config.json | 分词器及配置 |
| vocab.json / merges.txt | 词表及合并规则 |

权重文件本身不是可执行程序，模型结构的实现由框架提供。推理引擎负责组织模型执行、请求调度、缓存和输出。

## 2. 手写一个最简单的推理循环

下面是学习时讨论的 Transformers 示例，目的是理解模型 forward 的输入输出，而不是复刻 SGLang。使用 greedy decoding，未实际运行验证，也未使用 chat template。

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(
    name, torch_dtype="auto"
).to("cuda").eval()

input_ids = tokenizer("介绍一下云计算", return_tensors="pt").input_ids.to("cuda")
generated = []

with torch.inference_mode():
    # Prefill
    output = model(input_ids=input_ids, use_cache=True)
    kv_cache = output.past_key_values
    next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    # Decode
    for step in range(100):
        token_id = next_token.item()
        if token_id == tokenizer.eos_token_id:
            break
        generated.append(token_id)
        if step == 99:
            break
        output = model(
            input_ids=next_token,
            past_key_values=kv_cache,
            use_cache=True,
        )
        kv_cache = output.past_key_values
        next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)

print(tokenizer.decode(generated, skip_special_tokens=True))
```

| 阶段 | 输入 | 输出 |
| --- | --- | --- |
| Tokenization | 文本 | Token IDs |
| Prefill | Prompt Token IDs | Logits、KV Cache |
| Sampling | 最后位置的 Logits | 下一个 Token ID |
| Decode | 新 Token ID、历史 KV Cache | 新 Logits、更新后的 KV Cache |
| Detokenization | Token IDs | 文本 |

Prefill 和 Decode 使用的是同一个模型，并不是两套权重。Sampling 不一定是随机采样，greedy 是确定性选择。

## 3. 一个请求的旅程

我目前对链路的理解是：API Server 接收 HTTP 请求 → Tokenizer → Scheduler 组织 Batch → Engine 执行模型并 Sampling → Detokenizer → API Server 流式返回。具体进程间消息和源码调用关系还需要走读确认。

Scheduler 有点像后端的请求管理模块，需要管理等待和运行中的请求、组织 Batch、判断 KV Cache 资源是否充足。

长 Prompt 的 Prefill 可能阻塞其他请求的 Decode，导致用户看到文字输出突然停顿。Chunked Prefill 可以把长 Prompt 拆成多个片段，给调度器更多安排 Decode 的机会。第二个片段需要第一个片段的 KV，第一个不需要第二个，因为有 Causal Mask。暂停期间只要 KV 仍然保留，就不需要重新计算。

## 4. KV Cache 管理

假设每个 Block 存储 4 个 Token，三个请求分别占用 12、8、8 个 Token，所有已分配 Block 都满了。如果只剩一个空闲 Block，即使下一轮总共只新增三个 Token，也不能让三个请求都继续，因为在这种独立分页分配模型下每个请求都需要一个新 Block。

之前容易把空闲 Token 槽位和空闲 Block 混在一起。Block 越小，内部碎片越少，但索引和管理开销可能越大。Block 是显存管理单位，不代表 GPU 一次只能计算一个 Block。

KV Cache 通常保留在 GPU 显存中。资源不足时，引擎可能采用排队、驱逐、抢占、重计算或 Offloading，具体取决于实现。

## 5. Prefix Caching 和 Agent 的关系

相同 Token 前缀在相同模型和位置等条件下，可以复用 KV Cache。后面的 Token 不会影响前面 Token 的计算。相同前缀的 Q、K、V 都相同，只是不需要缓存历史 Q。

这对 Agent 开发比较有用：

- System Prompt 和 Tools Definition 尽量稳定，放在动态用户消息之前（具体受 Chat Template 影响）。
- 避免在稳定前缀中插入动态时间戳或随意改变工具顺序。
- Context Compaction 修改中间历史时，不仅修改的部分需要重新计算，后面未修改的历史通常也无法继续复用原 KV。

每次 API 请求可能都会发送系统提示词和工具定义，但单次完整上下文中通常不需要为每轮历史重复保存一份。

## 6. 缓存命中率不等于推理速度

如果历史 20,000 Token 的 KV Cache 全部命中，新增 100 Token，那么只需要计算新增的 KV，但最后一个 Token 仍需与 20,100 个 Token 的 K 计算相关性（包括自身，假设 Full Attention）。

Decode 每轮只输入一个 Token，但 Attention 范围随上下文增长。相同模型下，单步 Decode 的 FFN 计算量基本相同，Attention 的计算量和历史 KV 访问需求则会随上下文增长。

TTFT 不只是 Prefill，还包括请求接收、分词、排队、调度、采样和首 Token 返回等开销。不能仅凭缓存命中率或理论点积次数判断实际延迟。

## 学习心得

今天对模型 forward、推理引擎和 KV Cache 之间的关系清楚了不少，也发现这些知识和 Agent 的上下文管理有关。具体的 Attention 公式目前没有太多实际实验场景，暂时不继续深入推导。后续更希望结合源码和真实性能问题来学习，而不是单纯记公式。

待完成：mini-SGLang 第二章源码调用链走读；运行上面的示例并验证输入输出。
