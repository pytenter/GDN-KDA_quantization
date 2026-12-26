# P0-1 动态选深机制实验

[中文报告](P01_GPU0_Results/REPORT.md) · [论文表格 PDF](P01_GPU0_Results/paper.pdf) · [部署与审计](../../deployment_variants/20261225/gdn_p01_gpu0_20261225_2247/) · [协议](P01_GPU0_Results/protocol.json)

一张 RTX 4090 的物理 GPU 0，TP1、batch 1。两个模型使用相同的 32 道已曝光 SPEED-Bench 开发题。8K、32K 各 16 题，按高低熵分层。这批数据用于机制分析，与双卡正式结果分开统计。

| 模型 | 输入 | 严格等预算时每轮多交付 token | 自然解码相对跨折打乱计划 | 自然解码相对 Fixed |
|---|---|---:|---:|---:|
| 9B | 8K | +0.904 | +31.965% | +19.002% |
| 9B | 32K | +0.883 | +23.955% | +13.356% |
| 4B | 8K | +1.049 | +28.685% | +17.279% |
| 4B | 32K | +0.949 | +26.308% | +14.313% |

严格等预算比较在 FORCE15 同前缀上固定每题深度直方图和总量，用题内随机置换期望作对照。自然生成的 SHUFFLED 采用同长度同熵的其他折校准池，实际预算允许随生成轨迹变化。两列衡量不同效应。每题三次配对作为同一个抽样单元，按题分层重采样 10,000 次。完整报告列出 95% 区间与八项主比较的 99.375% 同时区间。

## 覆盖与复算

704 条请求包括 576 条计时（64 条 AR、512 条投机）、64 条强制链、64 条独立校准。FULL40 与 SHUFFLED 有 192 对。72 条资格和预热另计。9B 首次资格审计遇到预热文件计数问题，在正式计时前修正审计并复核原资格记录。[异常记录](P01_GPU0_Results/audit.json) · [修订说明](P01_GPU0_Results/code/correction.txt) · [审计补丁](P01_GPU0_Results/code/audit_fix.patch)

[脱敏记录](P01_GPU0_Results/measurements.csv) · [同预算结果](P01_GPU0_Results/budget.csv) · [自然生成](P01_GPU0_Results/online.csv) · [配对区间](P01_GPU0_Results/paired.csv) · [逐题结果](P01_GPU0_Results/per_unit.csv)

在本页所在目录使用 Python 3.10+ 和 NumPy 执行。

```bash
set -eu
sha256sum -c CHECKSUMS.sha256
cd P01_GPU0_Results
sha256sum -c CHECKSUMS.sha256
python3 -B recompute.py
```

脱敏包 `P01_GPU0_Results.zip` 的 SHA-256 为 `157b0b92957042dfb2ada7f4dc03a4418f1862a1dce36f176a463534e766064d`。仓库按原包展开，保留包内校验清单。原始 token、模型和服务日志仅保存在授权机。
