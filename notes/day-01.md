# Day 01 · 部署第一个 SGLang 服务

> 2026-12-13 · Part 0.2 · 已完成

今天的目标很简单：在 Windows 电脑上通过 WSL2 跑起 Qwen3-0.6B，并发送第一个推理请求。原以为装个 Python 包就能启动，实际却一路遇到了 WSL 下载、C 编译器和 CUDA 算子编译的问题。这些问题也让我开始理解推理服务背后的软件栈。

参考课程：[部署你的第一个 SGLang 服务](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part0/Part0-%E9%83%A8%E7%BD%B2%E4%BD%A0%E7%9A%84%E7%AC%AC%E4%B8%80%E4%B8%AASGLang%E6%9C%8D%E5%8A%A1.md)。

## 1. 实验环境

| 项目 | 环境 |
| --- | --- |
| 操作系统 | Windows 11 + WSL2 / Ubuntu 24.04 LTS |
| GPU | NVIDIA GeForce RTX 5060 Ti，8 GB |
| Windows NVIDIA 驱动 | 621.14 |
| 驱动报告的 CUDA 兼容版本 | 13.5 |
| Python | 3.12.3 |
| SGLang | 1.0.0 |
| GCC | 13.3.0 |
| FlashInfer | 0.7.4 |
| 教学模型 | Qwen/Qwen3-0.6B |

`nvidia-smi` 在 Windows 和 WSL 中都能识别显卡。需要注意：它显示的 CUDA 版本是驱动支持的 CUDA 版本，不等于实际安装的 CUDA 编译器或 Python 依赖版本。

## 2. 实验过程

### 2.1 搭建 Linux 环境

SGLang 的本课部署路径依赖 Linux，不支持原生 Windows。WSL2 提供 Linux 内核和虚拟化运行环境，Ubuntu 提供用户空间、系统库与软件包管理器。GPU 通过 Windows NVIDIA 驱动提供给 WSL2 使用，不需要在 Ubuntu 内重新安装显卡驱动。

两种自动安装命令均返回 HTTP 403：

```powershell
wsl --install -d Ubuntu-24.04
wsl --install --web-download -d Ubuntu-24.04
```

最终采用手动安装：从 [WSL 官方发布页](https://github.com/microsoft/WSL/releases) 下载 x64 MSI，安装后通过 `wsl --version` 验证；再安装 Ubuntu 的 AMD64 `.wsl` 镜像（国内镜像站可用于加速），创建 Unix 用户。WSL 安装失败的确切网络原因尚未确定。

Ubuntu 内运行：

```bash
nvidia-smi
python3 --version
```

apt 下载较慢，修改 Ubuntu 24.04 的 `/etc/apt/sources.list.d/ubuntu.sources`，切换至清华镜像后继续。

### 2.2 安装 SGLang

第一课只需要部署服务，不需要克隆课程仓库或 SGLang 源码。

```bash
sudo apt update
sudo apt install -y python3-venv
python3 -m venv ~/sglang-env
source ~/sglang-env/bin/activate

export PIP_INDEX_URL=https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
export UV_DEFAULT_INDEX=https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
pip install --upgrade pip
pip install uv
uv pip install --prerelease=allow sglang
python3 -c "import sglang; print(sglang.__version__)"
```

实际输出 `1.0.0`。这里使用独立虚拟环境隔离 Python 依赖；镜像可能存在同步延迟，安装时仍需关注具体版本。

### 2.3 下载模型并启动

```bash
uv pip install modelscope
export SGLANG_USE_MODELSCOPE=true
sglang serve \
  --model-path Qwen/Qwen3-0.6B \
  --host 127.0.0.1 \
  --port 30000 \
  --mem-fraction-static 0.6 \
  --context-length 8192
```

原教程使用 `python3 -m sglang.launch_server`，安装的版本提示推荐 `sglang serve`，因此改用新入口。显存比例与上下文长度是针对本地 8 GB GPU 的实验设置，监听地址限制为本机。

首次启动长时间没有输出，后来 ModelScope 正常开始下载。日志显示 `model.safetensors` 约 1.50 GB，下载速度一度达到 54.9 MB/s。第二次启动直接复用本地权重。

## 3. 踩坑记录

### 缺少 C 编译器

模型权重与 KV Cache 均已加载，但在 Prefill CUDA Graph 捕获阶段失败：

```text
RuntimeError: Failed to find C compiler.
```

处理：

```bash
sudo apt install -y build-essential python3-dev
export CC=gcc
gcc --version
```

重新启动后已通过此前缺少 C 编译器的环节。

### FlashInfer 的 CUDA 编译器与头文件不匹配

第二次启动在 FlashInfer 的 JIT 编译阶段失败：

```text
RuntimeError: Ninja build failed.
CUDA compiler and CUDA toolkit headers are incompatible, please check your include paths
```

日志显示调用了虚拟环境中的 `nvcc`，并使用 FlashInfer 的 CCCL 头文件。具体冲突的组件版本尚未确认。可以通过以下命令进一步定位：

```bash
nvcc --version
uv pip list | grep -Ei 'cuda|nvidia|torch|flashinfer|triton'
```

切换 Attention 与采样后端，先验证基础推理服务，不重新安装 CUDA 依赖：

```bash
sglang serve \
  --model-path Qwen/Qwen3-0.6B \
  --host 127.0.0.1 \
  --port 30000 \
  --mem-fraction-static 0.6 \
  --context-length 8192 \
  --attention-backend triton \
  --sampling-backend pytorch
```

切换后端后成功绕过该错误，但又遇到了 SGLang 自身 JIT 模块的链接问题。FlashInfer 的根因仍未修复。

### CUDA Runtime 动态库链接失败

切换 Triton 与 PyTorch 后，SGLang 自身的 QK-Norm 和 fused RoPE JIT 模块仍需要编译和链接 CUDA 代码。NVCC 编译成功，但链接器报错：

```text
/usr/bin/ld: cannot find -lcudart: No such file or directory
```

检查发现虚拟环境中已经存在 `nvidia/cu13/lib/libcudart.so.13`，但缺少无版本后缀的链接名，且 JIT 构建命令使用的库目录与实际目录不同。采用以下局部修复：

```bash
export CUDA_LIB="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cu13/lib"
# 仅在确认 libcudart.so.13 存在、libcudart.so 不存在时创建
ln -s libcudart.so.13 "$CUDA_LIB/libcudart.so"
export LIBRARY_PATH="$CUDA_LIB${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

`LIBRARY_PATH` 用于编译链接，`LD_LIBRARY_PATH` 用于运行时动态库搜索。保持 Triton/PyTorch 后端以及原有显存参数，重启后成功完成初始化。此修复针对本次虚拟环境，不代表 FlashInfer 版本冲突已经解决。

## 4. 从日志中学到了什么

### 模型权重不是全部显存开销

第二次启动日志：

```text
Load weight end. elapsed=1.45 s, type=Qwen3ForCausalLM,
avail mem=5.61 GB, mem usage=1.18 GB.
KV Cache is allocated. dtype: torch.bfloat16,
#tokens: 27039, K size: 1.44 GB, V size: 1.44 GB
```

| 项目 | 日志记录 |
| --- | ---: |
| 模型权重显存占用 | 1.18 GB |
| Key Cache | 1.44 GB |
| Value Cache | 1.44 GB |
| 权重与 KV Cache 合计 | 4.06 GB |
| KV Cache 池容量 | 27,039 tokens |

这些数字不包括 CUDA Graph、其他运行时开销以及桌面显存。KV Cache 池容量也不是单个请求的最大上下文长度，本次配置的上下文上限为 8,192 tokens。

KV Cache 用于缓存历史 token 的 Key 和 Value，避免 Decode 时重复计算它们。这次实验中，仅 KV Cache 的分配量就超过了模型权重的两倍。推理引擎的价值显然不止于调用一次模型 forward，还涉及如何管理显存、复用缓存和调度请求。

### CUDA 不是一个单独的软件包

```mermaid
flowchart TD
    A[HTTP API / SGLang] --> B[PyTorch / Attention backend]
    B --> C[Triton / FlashInfer / CUDA kernels]
    C --> D[CUDA runtime and NVIDIA driver]
    D --> E[RTX 5060 Ti]
```

驱动正常、模型能加载，不代表所有 GPU 算子都可以正常编译。GCC、NVCC、CUDA headers 和底层库版本之间的关系也是 AI Infra 环境的一部分。

### 推理引擎的启动不是简单加载模型

本次日志实际观察到的顺序为并行环境初始化、模型加载、KV Cache 分配、Prefill CUDA Graph 捕获。最后一次启动完成了初始化，HTTP 服务于 23:22:44 就绪，随后 `/model_info` 返回 HTTP 200。CUDA Graph 的作用是复用预先捕获的 GPU 执行流程，降低重复提交的开销；它也会增加启动阶段的工作量和一定的显存开销。

## 5. 最终验证

- [x] Windows GPU 和驱动检查
- [x] WSL2 与 Ubuntu 安装
- [x] Python 虚拟环境与 SGLang 安装
- [x] 模型下载与权重加载
- [x] KV Cache 分配
- [x] 服务初始化及 HTTP 服务启动
- [x] 首次 Chat Completions 请求返回模型回答

最终使用 Triton Attention、PyTorch sampling，保留 CUDA Graph。服务于 23:22:44 启动，`/model_info` 返回 HTTP 200。`/health` 请求没有返回可见正文；没有记录 HTTP 状态码，因此不单独声称该检查成功。

```bash
curl -s http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"用一句话介绍一下你自己。"}],"max_tokens":512,"chat_template_kwargs":{"enable_thinking":false}}'
```

真实返回的关键字段：

```json
{
  "model": "Qwen/Qwen3-0.6B",
  "choices": [{
    "message": {"role": "assistant", "content": "我是一个AI助手，致力于提供帮助和支持。", "reasoning_content": null},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 17, "completion_tokens": 11, "total_tokens": 28, "reasoning_tokens": 0}
}
```

推理成功，输出正常结束，思考 token 数为 0。没有采集请求耗时或吞吐量，暂不报告性能指标。

## 6. 今日心得

我以前更多从 Agent 应用侧使用模型 API，把模型当作一个 HTTP 服务。今天开始从服务提供者的视角看待这个接口：请求背后还有模型权重、GPU 算子、显存池和执行调度。

第一课的目标是把这个服务跑通，而不是一次解决所有优化问题。先建立可运行的基线，再逐步研究 Prefill / Decode、KV Cache、CUDA Graph 和调度器，最终理解 Mini-SGLang 的实现。
