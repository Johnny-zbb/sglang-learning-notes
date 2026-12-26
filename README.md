# SGLang Learning Notes

从 Agent 应用开发走向 AI Infra：记录 SGLang 的学习、实验、踩坑与推理引擎原理。

学习主线：[Datawhale · zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang)。本仓库是个人学习记录，不是课程的镜像或官方文档。

## 学习日志

| 日期 | 主题 | 状态 |
| --- | --- | --- |
| 2026-12-13 | [Day 01 · 部署第一个 SGLang 服务](notes/day-01.md) | 已完成 · 首次推理成功 |
| 2026-12-16 | [Day 02 · 从推理原理到性能优化](notes/day-02.md) | 已完成 · 并发与 CUDA Graph 实验 |
| 2026-12-20 | [Day 03 · GPU 入门](notes/day-03.md) | 课程笔记与课后题参考答案 · 待个人复习 |
| 2026-12-22 | [Day 04 · mini-SGLang 推理引擎架构](notes/day-04.md) | 课程笔记与课后题参考答案 · 待源码验证 |
| 2026-12-26 | [Day 05 · 一个请求的旅程](notes/day-05.md) | 理论问答笔记 · 待源码走读与实验 |

## 学习目标

- 在本地 GPU 上运行模型推理服务，理解服务启动与请求处理。
- 理解 Prefill、Decode、KV Cache、请求调度与 CUDA Graph。
- 跟随课程实现 Mini-SGLang，逐步理解推理引擎的设计与实现。

## 实验环境

Windows 11 + WSL2 (Ubuntu 24.04 LTS)，RTX 5060 Ti 8 GB，32 GB RAM。

启动脚本：[scripts/start-sglang.sh](scripts/start-sglang.sh)，针对 Day 01 的现有虚拟环境整理（组合脚本未单独实测）。
