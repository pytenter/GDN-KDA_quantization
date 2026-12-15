# Utility-v4 · 历史预测分歧反馈

**正式确认完成 624/624 条。** SPEED-Bench 8K、32K 各 8 道提示，13 种策略，各重复 3 次，按同一题、重复和物理卡配对。V4 分歧反馈在 8K 略高于 V3，在 32K 略低于 V3。两个差值的区间均跨零，尚无稳定的额外吞吐收益证据。

| 策略 | 8K 解码 tok/s | 32K 解码 tok/s |
|---|---:|---:|
| V3 同题基线 | 161.857 | **137.764** |
| 开发集最佳静态调度 | 157.713 | 134.495 |
| V4 仅当前草稿 | 158.651 | 132.144 |
| V4 加入历史接受长度 | 157.767 | 117.484 |
| **V4 加入历史分歧** | **162.818** | 133.591 |
| V4 收益损失加权训练 | 154.555 | 116.371 |

分歧反馈相对 V3 的汇总增幅分别为 +0.594% 和 −3.029%，按题聚类的 95% 区间为 [−3.941%, 3.080%] 和 [−19.018%, 21.494%]，按题汇总三次后分别胜 2/8、4/8。24 组配对中输出哈希一致的分别有 3 组和 0 组。结果反映实际自由生成负载，长度和内容变化会影响总吞吐。

## 证据和复算

- [中文研究报告](REPORT.md) · [10 张图 PDF](Utility-v4.pdf) · [图表 CSV 和 PNG](selection/figures/) · [实验协议](PROTOCOL.md)
- [正式全表](test/T1.csv) · [分组结果](test/T10.csv) · [逐请求](test/requests.csv) · [配对区间](test/paired.csv) · [逐题变化](test/per-prompt.csv) · [留一题分析](test/sensitivity.csv) · [首次分叉位置](test/divergences.csv)
- [正式设备与版本](test/manifest.json) · [题单](test/prompts.json) · [冻结决策](config/freeze.json) · [运行规则](config/rules.json) · [开发集](dev/T1.csv) · [代码与命令](../../deployment_variants/20261215/gdn_mtp_target_feedback_v4/README.md)
- [离线预测与对照](selection/T2-promoted.csv) · [分歧贡献](selection/M6-promoted.csv) · [长档保留及损失](selection/T7-promoted.csv) · [计时诊断](selection/T8.csv) · [成本修正](selection/price-correction.csv)

开发集每档 16 题，各重复两次，768 条中 320 条来自已核验的 V3 筛选和对照。V4 开发阶段的收益损失加权候选以 F 为输入。开发后选中 compactD，正式阶段使用同输入的加权模型。开发集两档均未超过各自的最强基线，按预设规则进入每档 8 题的小面板。确认题不用于上述选择。

首次开发拟合误读了旧决策价格 143.763 μs。修正后从 480 次独立测量得到 54.877 μs，并重新拟合和执行开发、资格与确认。旧版本没有正式请求。正式表只采用修正后的结果。历史来源差异见 [版本摘要](../../deployment_variants/20261215/gdn_mtp_target_feedback_v4/price-versions.json)。

线上吞吐、同前缀离线预测和单独的 GPU 探针分表保存。报告中 `selection` 是训练折与机制分析，`selected-controls` 单列开发后入选特征族的负对照。公开分叉表保留首处分叉位置、输出长度以及可核对的题目键，省略生成内容。
