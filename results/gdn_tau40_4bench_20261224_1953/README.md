# TAU40 四基准组件消融 · Qwen3.5-9B 与 4B

[中文报告](REPORT.md) · [主表与机制附表](tables/REPORT.md) · [实验代码与复算方法](../../deployment_variants/20261224/gdn_tau40_4bench_20261224_1953/) · [独立复算记录](independent.txt)

本轮在两张独立 RTX 4090 上重新生成并计时。每卡 2,080 条，共 832 条普通解码和 3,328 条投机请求。投机输出与本轮同卡 AR 的 token、长度、终止原因及输入历史全部一致。每组每题仅测一次，区间反映题间抽样不确定性。SPEED 使用已曝光开发题。短任务复用此前 P2 题单。

| 模型 | 动态预测对静态曲线 | 统一停止对关闭锁定与补齐 |
|---|---:|---:|
| Qwen3.5-9B | +12.209% | +2.550% |
| Qwen3.5-4B | +12.233% | +5.328% |

上表先将 SPEED 两档等权合并，再将四个基准的解码倍率取几何平均，仅作描述。STATIC40 保留 F1b 计算及读回，不能代表原生 Fixed-5。两种对照的分母不同，百分比不能相加。逐项结果保留了题级胜负，以及 9B HumanEval 中单独补齐的端到端增益区间跨零的情况。

| 文件 | 内容 |
|---|---|
| [rates.csv](tables/rates.csv) | 50 组解码与端到端吞吐、相对 AR 倍率、首包、深度、连续接受及轮时 |
| [effects.csv](tables/effects.csv) | 80 项配对比较，含各卡增益、题级胜平负、逐项区间与 20 项主比较同时区间 |
| [aggregate.csv](tables/aggregate.csv) | 48 行短任务、SPEED 与四基准等权汇总 |
| [depth.csv](tables/depth.csv) | 实际深度 1～15 的轮数与占比 |
| [题单](panel.csv) · [完整队列](jobs.csv) | 按题分卡的 352 个独立样本，每模型 416 个输入 |
| [短任务 GPU 0](short/gpu0.csv) · [GPU 1](short/gpu1.csv) | MT-Bench、GSM8K、HumanEval，合计 3,840 条 |
| [长任务 GPU 0](speed/gpu0.csv) · [GPU 1](speed/gpu1.csv) | SPEED 8K、32K，合计 320 条 |
| [短任务明细](short/public/) · [长任务明细](speed/public/) | 流式累计计数及相对时钟、逐轮动作与验收计数，不含原文或 token ID |
| [时间线](timeline.json) · [完成标记](DONE.json) | 阶段时间、温度样本与最终覆盖 |
| [服务器复算](server_independent.txt) · [本地复算](independent.txt) | 分别校验 781,056 个流式包与 380,242 个投机轮次，复核 50,000 次分层配对重采样 |

## 无 GPU 核验

在仓库根目录运行以下命令。完整核验同时检查代码来源和统计结果。原始 token 逐项比对在授权机执行，公开材料只包含计数、摘要和通过标记。

```bash
python3 -B deployment_variants/20261224/gdn_tau40_4bench_20261224_1953/verify_release.py
```

仅核对四张表可运行 [recount.py](recount.py)。[report.py](report.py) 从此批次冻结的表和结论生成 REPORT.md。RELEASE.sha256 对应服务器脱敏导出，CHECKSUMS.sha256 覆盖整个结果目录。各阶段的 config.json、instrumentation.json、checks/qualification.json 和 events.json 分别记录配置、运行路径、资格核验和引擎事件。4B 上游未提供独立 revision 字符串，保留了权重、模板和冻结配置摘要。
