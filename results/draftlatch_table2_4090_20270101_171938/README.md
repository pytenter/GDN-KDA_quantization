# DraftLatch Table 2 · Qwen3.5-9B / 4B 组件消融

[中文复核报告](review/REPORT.zh.md) · [单页 PDF](review/Table2.pdf) · [LaTeX 三线表](review/Table2.tex) · [英文消融段落](review/ablation.tex) · [完整复核包](DraftLatch_Table2_Review.zip) · [实验代码与复算](../../deployment_variants/20270101/draftlatch_table2_4090_20270101_171938/)

在五任务等权汇总中，动态预测对应的解码增益为 **9B +13.502%、4B +13.203%**。在逐步决策之上使用一步前瞻停止，净增益分别为 **+0.454% 和 +2.068%**。9B 的 SPEED 8K 单项为 −0.175%，95% 区间 [−0.427%, +0.090%]，尚无明确提速证据。

| 模型 | 对照 | 解码吞吐变化 | 逐项 95% 区间 | 端到端变化 |
|---|---|---:|---:|---:|
| 9B | Step / S5 | +13.502% | [+13.094%, +13.927%] | +13.223% |
| 9B | DL / Step | +0.454% | [+0.295%, +0.618%] | +0.475% |
| 9B | DL / S5 | +14.017% | [+13.633%, +14.422%] | +13.761% |
| 4B | Step / S5 | +13.203% | [+12.766%, +13.657%] | +12.876% |
| 4B | DL / Step | +2.068% | [+1.908%, +2.232%] | +2.048% |
| 4B | DL / S5 | +15.544% | [+15.115%, +15.984%] | +15.188% |

S5 指保留每轮四次预测与读回的 Static-5。Step 指按 m+1 判断的 Stepwise，DL 指按 m+2 判断并补齐的 DraftLatch single104。两者均使用 τ=0.40，最大深度 15。DL / Step 同时包含每轮交付和轮时变化，无法据此单独估计同步开销。

## 数据边界

- 新测普通 RTX 4090 共 1,536 条。RoleBench 和 Arena-Hard v2.0 Creative Writing 每模型各 80 题，上限 1,024。SPEED-Bench 8K 高熵 open_books 每模型 32 题，上限 4,096。每题四法，9B 与 4B 各 768 条。32 条资格和预热单列。1,152 条投机输出与同卡 384 条新测 Aligned AR 逐 token 和终止记录一致。
- 复用 [DL20556](../draftlatch_single104_20261229_2330/) 中的 2,048 条 RTX 4090 D 记录，仅 MT-Bench 和 GSM8K。共 3,584 条，按同卡同任务总量求比值，再按卡和五项任务等权几何平均。采用 50,000 次配对抽样，MT 双轮绑定。不同硬件只合并相对变化。题单曾经使用，本表属于补充消融。
- 首次尝试因共卡中断，隔离的 555 条记录均未纳入。最终批次用时约 2 小时 40 分，2,311 次遥测未发现共卡。与历史批次相比，64 条 8K 记录存在计数字段变化，详见[跨批记录](received/DL1536_Results/cross_run.csv)和中文报告。历史记录无法定位首次 token 分歧。
- 原结果包保留两位小数版报告。复核版由相同浮点数据生成三位小数表格。[复核包内说明](review/README.md)中的路径相对于解压后的根目录。直接从本仓库复算请使用上方实验代码入口。

## 复核材料

[Table 2 数据](received/DL1536_Results/table2.csv) · [分任务](received/DL1536_Results/by_workload.csv) · [独立区间](review/intervals.csv) · [合簇敏感性](received/DL1536_Results/sensitivity.csv) · [历史表](review/historical_table.csv)

[新测逐请求数据](received/DL1536_Results/timings.csv) · [历史复用行](received/DL1536_Results/reuse.csv) · [原脱敏结果包](received/DL1536_Results.zip) · [复算记录](RECOMPUTE.txt) · [发布清单](SHA256SUMS)

复核包 SHA-256 为 95c32d7517ab187b472981905bdfeca2bf383b7e49d88cbeb79b83e8c010447c。
