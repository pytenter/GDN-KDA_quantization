# Qwen3.5-4B 自适应投机解码迁移

**在 8 道换题复核题上，直接迁移 9B 的 C5-11 取得最高解码吞吐。** 两种自适应方法均在四个卡与长度组合中超过初筛时冻结的分组最佳固定深度。

| 4B 方法 | 8K 解码 | 32K 解码 | 综合解码 | 综合端到端 |
|---|---:|---:|---:|---:|
| M1 · 沿用 9B 价格 | +6.657% | +6.814% | +6.735% | +5.050% |
| M2 · 按 4B 成本重定价 | +5.258% | +5.349% | +5.303% | +3.984% |

预设主比较为 M2 对分组最佳固定深度。两张卡分别快 5.575% 和 5.032%，综合按同卡同题的四组速率比等权取几何平均。M2 每轮比 M1 交付更多，但增加的轮耗时更高，综合解码比 M1 慢 1.342%。两张卡复用同一组题，样本仍为 8 道开发题。

[代码与授权环境复跑](../../deployment_variants/20261221/gdn_4b_transfer_20261221_2040/) · [逐题结果](T7_paired.csv) · [分项对照](T5_breakdown.csv) · [全部固定深度](T1_fixed_depth.csv) · [同前缀 Oracle](T3_oracle.csv) · [正确性核验](correctness.json)

本目录保留指定 16 道开发题的计时、逐轮计数、环境摘要和复算入口。主报告可用浏览器直接打开 [REPORT.html](REPORT.html)，也可阅读 [REPORT.md](REPORT.md)。HTML 自带曲线。原始题面、输出 token、候选和设备标识仅留在授权环境。

## 从脱敏记录重新计算

在此目录执行以下命令。复算使用 Python 3.12 标准库。已附曲线，从头画图时另需 matplotlib。

```bash
python3 -B verify_release.py
tmpdir=$(mktemp -d)
python3 -B recompute.py "$tmpdir"
python3 -B verify_release.py "$tmpdir"
python3 -B build_report.py
```

复算器不导入服务端统计代码。按题、卡和方法检查输入与输出哈希、长度和结束原因，逐行核对 k、k+1、计数和上下界，再按三次计时重建同前缀曲线和全局比值 Oracle。用闭式最小二乘复算斜率、截距、ρ 与 15 档价格，和服务端 NumPy 拟合相互核对。服务器额外直接比较原始 token 向量和候选链。脱敏包不含这些原文，因此本地只对哈希与统计做独立审计。

初筛与复核的逐轮计数文件采用 gzip 压缩，复算脚本直接读取。独立复算只需本目录。下载 HTML 后可在本地浏览器查看完整图表。

## 表和原始记录

| 文件 | 用途 |
|---|---|
| T1_fixed_depth.csv、T1_requests.csv | 8 道初筛题，A1 与 15 档原生固定深度。geomean_tps 用于分组冻结，decode_tps 是总交付量除以总时间 |
| T2_acceptance.csv | 同前缀第 1～15 枚的无条件、条件连续命中率和实际追加交付量 |
| T3_oracle.csv、T3_chosen.csv | 三个动作集，完整固定基线和动作集内基线，全局离线最优动作 |
| T4_cost.csv | 独立测量的固定深度墙钟与各阶段 GPU 耗时。子项存在包含关系 |
| T4_probe.csv、T4_controller.csv、T4_forecasts.csv | 同前缀同动作的控制开销、读取等待、预测与边际价格。覆盖和接受比例使用 0～1 |
| T4_allocation.csv | 同一批起点在原生动作计时和实际控制计时下的差别，changed 为两种价格改变选择的起点数 |
| T5_adaptive.csv、T5_relative_pct.csv、T5_breakdown.csv | 换题后每卡每长度及分组的实际吞吐、平均轮耗时、峰值显存和收益百分数 |
| T6_depth_distribution.csv | 每档选深次数及长链比例，prefix 为同前缀，natural 为自然生成 |
| T7_paired.csv | 8 道复核题各自在两卡上的四种方法与输出摘要 |
| T7_questions.csv | 逐题配对的收益及同时去掉两卡同一道题后的敏感性复算 |
| T8_compare9.csv | 相同题号与上限下历史 9B 和本轮 4B 的回合计数对照 |
| correctness.json、manifest.json、metrics.json | 核验计数、冻结配置与主要指标 |
| data/short*、screen*、confirm* | 独立短测、初筛与复核收据。每条请求与每轮记录用 gpu、key、method 连接 |
| data/fork*、ctrl* | 固定动作和控制器回放。用 gpu、key、generated 和 prefix 连接。带 events 的分项诊断与正式整轮计时分开 |
| data/9b_rounds.json、9b_stages.csv | 历史 P1 的脱敏参考。各轮依次为 k、接受数、交付数、判断次数、额外读取、轮间隔 ns、等待 ns |
| data/ledger.json | 每个运行进程的命令、总持续时间和退出码。包含早期部署失败和替代的预检，不进入正式计时 |
| data/runs.json、model.json、mtp.json、checks*.json、shard_check.json | 每次引擎启动、模型校验、MTP 加载逐项哈希、控制器检查和独立实卡边界复现 |

计时的解码部分剔除首个非空流式包。每轮实际交付数的平均值按首枚后输出量除以产生交付的轮数计算。流式整题包含 prefill，不包含服务启动、编译和预热。首轮测量保留正常停止与触顶。各条件初筛方法只跑一次，微小差距不能说明稳定排序。两卡上的同一道复核题只算一个独立题目。
