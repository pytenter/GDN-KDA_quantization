# DraftLatch 与 SVIP 在三项单请求任务上的吞吐

[完整中文复核报告](实测复核.md) · [原始统计报告](share/REPORT.zh.md) · [实验代码](../../deployment_variants/20270101/draftlatch_bench4090_20270101_013045/) · [脱敏结果 ZIP](DraftLatch_Bench4090_Results.zip) · [复算回执](RECOMPUTE.txt)

**留题复测中，DraftLatch single104 对 svip-tuned 的三任务等权几何平均解码增益为 9B +3.481%、4B +5.708%。** 六项解码对比经 Bonferroni 校正后下界均高于零。本次为单独的吞吐验证，保留此前主表与各批次的原始口径。

| 模型 | 留题任务 | AR tok/s | SVIP tok/s | DraftLatch tok/s | 解码增益 | 配对 95% 区间 | 端到端增益 |
|---|---|---:|---:|---:|---:|---:|---:|
| 9B | RoleBench 英文指定角色 | 53.002 | 80.170 | 83.806 | +4.535% | [4.085%, 4.994%] | +4.470% |
| 9B | LongFact-Concepts | 52.969 | 96.670 | 99.325 | +2.746% | [2.275%, 3.199%] | +2.731% |
| 9B | Arena-Hard v2 创意写作 | 52.952 | 87.768 | 90.550 | +3.170% | [2.690%, 3.666%] | +3.134% |
| 4B | RoleBench 英文指定角色 | 93.427 | 133.006 | 142.023 | +6.779% | [6.294%, 7.273%] | +6.649% |
| 4B | LongFact-Concepts | 93.299 | 157.656 | 166.061 | +5.331% | [4.925%, 5.740%] | +5.260% |
| 4B | Arena-Hard v2 创意写作 | 93.225 | 148.797 | 156.269 | +5.022% | [4.506%, 5.551%] | +4.940% |

GPU 0 运行 9B，GPU 1 运行 4B。每卡 TP1、batch 1，非思考贪心，输出最多 1,024 枚。保留完整词表、原生 NEXTN、FP32 GDN、ReplaySSM 32 槽、完整 BF16 KV、32 路 Split-KV 和 CUDA Graph。DraftLatch 固定 τ=0.40、K=15。无训练或重新选参。

- 两卡共 24 条资格、708 条初筛、1,416 条留题。每模型 118 条初筛和 236 条留题，每题三法各测一次。有效批次历时 3 小时 11 分 10 秒。正式投机输出 1,416/1,416 与同卡 AR 逐 token 一致。
- 纯解码汇总首包后总交付和总时间。每阶段分别配对抽样 50,000 次，角色内抽题、LongFact 按主题抽样、创意写作按题抽样。明细中 lower_family 与 upper_family 为针对六项解码对比的同时校正区间。每题单次测量，无法量化同题复测波动。两模型在 LongFact 均有 70/76 条触顶，结论仅适用于本次长度预算。没有评估原基准质量分数。
- 角色任务的两条留题源消息在原模板下渲染相同。每模型留题保留 236 条计时记录，共 235 种渲染输入。另做[同渲染记录绑定重抽](RB_cluster_sensitivity.csv)，未改变结论。第一次网络取数受阻和原输入重复检查中止都发生在测速前，修正后独立建批。

## 归档与验证

[初筛](share/01_pilot_effects.csv) · [留题](share/02_holdout_effects.csv) · [留题逐题配对](share/02_holdout_pairs.csv) · [机制分析](share/02_holdout_mechanism.csv) · [执行顺序](share/02_holdout_ordering.csv) · [2,124 条计时](extra/timing.csv) · [设备统计](extra/runtime.csv) · [协议](share/protocol.json)

从仓库根目录执行以下命令，使用 Python 3.10+ 和 NumPy。原环境为 NumPy 2.3.5。

```bash
python3 -B deployment_variants/20270101/draftlatch_bench4090_20270101_013045/verify_release.py
```

[ZIP 摘要](DraftLatch_Bench4090_Results.zip.sha256) 与 [包内清单](SHA256SUMS) 对应原脱敏交付。解压后还可直接执行 `python3 -B recheck.py`。审计和导出脚本需要原机私有记录。私有题面、原始 token、生成文本、日志、设备 UUID、权重和实际环境文件均未收录。
