# Qwen3.5-9B 与 4B 的 2,048 token 任务质量复测

[中文报告](delivered/质量复核报告.md) · [论文 PDF](delivered/paper.pdf) · [LaTeX](delivered/paper.tex) · [代码和复算步骤](../../deployment_variants/20261226/gdn_quality_dual2048_20261226_2229/) · [脱敏结果包](delivered/Quality_Dual2048_Results.zip)

两张 RTX 4090 共完成 11,864 次正式生成，另有 16 次资格检查。Fixed 和 TAU40 的 5,932 次投机生成均与同模型同卡的 A1 逐 token 一致，长度和停止记录也全部相同。A0 使用原版普通解码，A1 使用 aligned2 普通解码。

| 模型 | 任务 | A0 | A1 | Fixed | TAU40 | A1 − A0 百分点及配对 95% 区间 |
|---|---|---:|---:|---:|---:|---:|
| 9B | GSM8K | 88.173% | 88.476% | 88.476% | 88.476% | +0.303 [−0.303, 0.910] |
| 9B | HumanEval | 84.146% | 82.927% | 82.927% | 82.927% | −1.220 [−3.049, 0.000] |
| 4B | GSM8K | 86.353% | 86.505% | 86.505% | 86.505% | +0.152 [−0.682, 0.986] |
| 4B | HumanEval | 76.829% | 76.220% | 76.220% | 76.220% | −0.610 [−3.049, 1.220] |

GSM8K 为数值准确率，HumanEval 为聊天模板下的 pass@1。每格分别有 1,319 题和 164 题。每题每方法只生成一次，保留全部触顶和解析失败样本。差值按未舍入计数计算。按题配对重采样 50,000 次，各项区间均包含零。本轮包含此前曝光题，样本一致性不能推出总体等价，耗时仅作同模型同卡诊断。

## 复核材料

- [逐题脱敏记录](delivered/scores.csv) · [汇总](delivered/summary.csv) · [配对统计](delivered/paired.csv) · [A0 与 A1 差异明细](delivered/A0_A1_differences.csv)
- [协议与评分环境](delivered/metadata.json) · [生成核验摘要](delivered/independent.json) · [最终验收](delivered/QUALITY_DONE.json) · [独立复算记录](delivered/verification.txt)
- [运行代码包](delivered/Quality_Dual2048_code.zip) · [结果校验值](delivered/ARTIFACTS.sha256) · [补充校验值](delivered/EXTRA.sha256)

原服务器完成双卡推理与 GSM8K 评分。服务器容器受限，HumanEval 在授权协调电脑恢复隔离评分，164 个官方参考解均通过。两个环境的 GSM8K 汇总和配对表逐字节一致。未重跑推理。
