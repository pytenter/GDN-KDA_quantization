# P0-C · Qwen3.5-9B 与 4B 单卡选深对照

[完整吞吐与区间](P0_local_results/REPORT.md) · [论文表格 PDF](paper.pdf) · [LaTeX](P0_local_results/paper.tex) · [逐项比较](P0_local_results/comparisons.csv) · [运行代码与复算说明](../../deployment_variants/20261226/gdn_p0c_hibana_20261226_1132/)

TAU40 在两模型的五档负载上均取得最高的解码吞吐点估计。相对同引擎 Hibana-style，四基准等权收益为 **9B +7.327%、4B +7.782%**。十个分项比较的 99.5% 同时校正区间下界均为正。最接近 TAU40 的对照为 SVIP，其中 9B 的 HumanEval 增益为 +0.526%，逐项 95% 区间为 [−0.362%, +1.348%]，该项优势尚未确认。

| 模型 | TAU40 的对照 | 四基准解码增益 | 逐项 95% 区间 | 端到端增益 |
|---|---|---:|---:|---:|
| 9B | Best Fixed (dev) | +9.749% | [8.942%, 10.593%] | +8.065% |
| 9B | SVIP | +1.806% | [1.505%, 2.101%] | +1.676% |
| 9B | Hibana-style | +7.327% | [6.931%, 7.756%] | +5.966% |
| 4B | Best Fixed (dev) | +9.343% | [8.844%, 9.842%] | +7.930% |
| 4B | SVIP | +3.284% | [2.957%, 3.605%] | +3.053% |
| 4B | Hibana-style | +7.782% | [7.417%, 8.162%] | +6.653% |

## 方法与覆盖

单张普通 RTX 4090，TP1、batch 1。两模型均使用 FP32 GDN、32 槽 ReplaySSM、完整 BF16 KV、原生 NEXTN 和 32 路分组 Split-KV。TAU40 固定 F1b 和 τ=0.40。Hibana-style 依据 [Hibana §3.3.1 式 (2)](https://arxiv.org/pdf/2611.10469) 适配轮前选深，在同一推理引擎中比较控制策略。每请求重置 q=0.75，EMA 权重 0.20，k 取 1–15，c 由独立开发题校准。按 MT、GSM、HE、8K、32K 的顺序，固定深度为 9B 的 3/5/8/5/4 和 4B 的 3/5/7/5/5。

每模型 64 场 MT-Bench 双轮对话、128 道 GSM8K、128 道 HumanEval，以及 SPEED-Bench 高熵 open_books 的 8K 和 32K 各 32 题。复用冻结题单，每题每方法计时一次，短任务上限 1,024，长任务上限 4,096，自然 EOS。主表包含 3,840 条短输入和 640 条长输入。全部 3,584 条投机输出均与同批 896 条 AR 的对应输入、输出 token、长度及停止原因一致。另有 120 条资格、256 条开发校准、60 条控制器资格，共 436 条，均排除在正式吞吐之外。

每项解码速度以首包后总交付量除以总解码秒数，端到端计入预填充。按题配对分层重采样 50,000 次，MT 的两轮一起移动。SPEED 的两档各占综合权重 1/8，其余三个基准各占 1/4，使用几何平均。区间反映题间不确定性，不能单独反映同题复测波动。

## 复核材料

- [配置和冻结参数](P0_local_results/run.json) · [执行证据](P0_local_results/evidence.json) · [开发校准](P0_local_results/calibration.csv)
- [逐请求脱敏记录](P0_local_results/requests.csv) · [逐轮动作与耗时](P0_local_results/rounds.csv.gz) · [流式时钟](P0_local_results/packets.csv.gz)
- [完整方法统计](P0_local_results/rates.csv) · [原结果清单](P0_local_results/CHECKSUMS.sha256) · [复算脚本](P0_local_results/recompute.py)

2026-12-26 21:14（北京时间）完成计时，21:16 通过服务器独立复算。协调端核验归档和全部文件摘要后，用原脚本复算通过。[复核入口](../../deployment_variants/20261226/gdn_p0c_hibana_20261226_1132/verify_release.py) 要求 CPython 3.11 和 NumPy 2.3.5。原脱敏 ZIP 的 SHA-256 为 `5924b9ae7303d6fae38455d83b51513cc8ac9a378c60735b324735919d851d9e`，本目录按原包展开保存，PDF 另由同份 LaTeX 源文件编译。私有提示、输出 token、模型和登录配置留在授权环境。
