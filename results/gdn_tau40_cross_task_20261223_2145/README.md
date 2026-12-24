# Qwen3.5-9B / 4B 的 TAU40 跨任务测速

[中文复测报告](COMPARISON.md) · [英文论文表 PDF](output/pdf/comparison.pdf) · [LaTeX 表格](output/pdf/comparison-tables.tex) · [两轮配对收益与区间](analysis/effects_both.csv) · [公开复算](REPRODUCE.md) · [实验代码](../../deployment_variants/20261223/gdn_tau40_cross_task_20261223_2145/)

两张普通 RTX 4090 各自运行 TP1、batch 1。每轮在同一批 16 场 MT-Bench 双轮对话、32 道 GSM8K 和 32 道 HumanEval 上测 2 个模型、15 种方法，共 2,880 次自然生成。两轮合计 5,760 次，复测沿用相同的题、卡和顺序。每个模型有 80 个独立抽样单位。这里只测生成性能，未判题、未执行生成代码。

## TAU40 相对四折折外固定深度

| 模型 | 任务 | 首测解码收益 | 复测解码收益 [95% 区间] | 复测端到端收益 [95% 区间] |
|---|---|---:|---:|---:|
| 9B | MT-Bench | +5.993% | +5.924% [4.372, 7.587] | +5.645% [4.133, 7.245] |
| 9B | GSM8K | +6.766% | +6.704% [4.935, 8.363] | +5.921% [4.259, 7.441] |
| 9B | HumanEval | +7.970% | +7.924% [5.194, 11.083] | +4.707% [1.163, 7.881] |
| 4B | MT-Bench | +4.236% | +3.897% [2.814, 6.083] | +3.544% [2.510, 5.621] |
| 4B | GSM8K | +3.504% | +3.271% [2.036, 5.716] | +2.520% [1.403, 4.711] |
| 4B | HumanEval | +4.442% | +4.244% [2.564, 6.120] | +1.540% [-0.228, 3.175] |

区间单位为百分比。六组的复测解码收益均为正。4B 在 HumanEval 的端到端区间跨零，不能据此确认端到端提速。每轮单独按卡、折分层，按题或整场对话配对重采样 10,000 次，每次从原生 Fixed-1～8 重新选择折外深度。两卡的吞吐比取等权几何平均。两次计时没有合并扩充样本，区间未校正多重比较。相同的执行顺序可能带来重复的顺序效应。

## 数据索引

| 内容 | 首测 | 复测 |
|---|---|---|
| 完整基线、解码与端到端结果 | [报告](first/public/REPORT.md) | [报告](repeat/public/REPORT.md) |
| 全部方法相对折外固定深度 | [CSV](first/vs_cv.csv) | [CSV](repeat/vs_cv.csv) |
| 每种方法的吞吐、首包和逐轮开销 | [吞吐](first/public/stats/rates.csv) · [分项](first/public/diagnostics.csv) | [吞吐](repeat/public/stats/rates.csv) · [分项](repeat/public/diagnostics.csv) |
| 逐请求计时与输出摘要 | [卡 0](first/public/gpu0.csv) · [卡 1](first/public/gpu1.csv) | [卡 0](repeat/public/gpu0.csv) · [卡 1](repeat/public/gpu1.csv) |
| 正确性与异常 | [核验](first/public/audit_raw.json) · [异常](first/public/ANOMALIES.md) | [核验](repeat/public/audit_raw.json) · [异常](repeat/public/ANOMALIES.md) |

[跨轮核验](analysis/replication.json)覆盖 2,880 对请求。两次输入、输出、长度和结束原因一致。2,688 对投机请求的动作、接受长度和提交轨迹也一致。[逐请求对照](analysis/paired_requests.csv)保留时间差。每轮 192 条普通解码用于同卡逐 token 对照。公开记录提供摘要和核验收据，原文、token 序列、私有运行日志和权重保留在授权环境。
