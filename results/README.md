# GDN / KDA 实验结果

## 2027 年 1 月 1 日 · DraftLatch Table 2 组件消融

[结果与复核包](../results/draftlatch_table2_4090_20270101_171938/) · [中文报告](../results/draftlatch_table2_4090_20270101_171938/review/REPORT.zh.md) · [Table 2 PDF](../results/draftlatch_table2_4090_20270101_171938/review/Table2.pdf) · [实验代码与复算](../deployment_variants/20270101/draftlatch_table2_4090_20270101_171938/)

五任务等权解码吞吐相对 Static-5 提升 **9B 14.017%、4B 15.544%**，相对 Stepwise 提升 **0.454%、2.068%**。普通 RTX 4090 新测 1,536 条，另复用 2,048 条历史计时，仅合并相对变化。


## 2027 年 1 月 1 日 · DraftLatch 八方法吞吐对比

[实测结果](../results/draftlatch_dl8_4090_20270101_095500/) · [中文报告](../results/draftlatch_dl8_4090_20270101_095500/REPORT.zh.md) · [八方法吞吐表](../results/draftlatch_dl8_4090_20270101_095500/八方法吞吐对照.csv) · [代码与复算](../deployment_variants/20270101/draftlatch_dl8_4090_20270101_095500/)

相对开发集选定的 Fixed-2，DraftLatch 在 RoleBench 上分别慢 0.595% 和 1.166%，在 Arena-Hard v2 创意写作上分别快 3.298% 和 3.448%（9B、4B）。两任务等权解码吞吐相对 SVIP 提升 **4.081% 和 5.796%**。

## 2027 年 1 月 1 日 · DraftLatch 对 SVIP 的三任务吞吐验证

[实测结果](../results/draftlatch_bench4090_20270101_013045/) · [中文复核报告](../results/draftlatch_bench4090_20270101_013045/实测复核.md) · [留题增益与区间](../results/draftlatch_bench4090_20270101_013045/share/02_holdout_effects.csv) · [代码与复算](../deployment_variants/20270101/draftlatch_bench4090_20270101_013045/)

RoleBench、LongFact-Concepts 和 Arena-Hard v2 创意写作共完成 2,124 条测速。留题三任务等权几何平均解码增益为 **9B +3.481%、4B +5.708%**。六项校正区间均高于零。

## 12 月 31 日 · DraftLatch 9B 与 4B 的 τ 扫描

[结果与校验](draftlatch_local_tau_20261231_133441/) · [中文报告](draftlatch_local_tau_20261231_133441/REPORT.zh.md) · [25 档初筛](draftlatch_local_tau_20261231_133441/tables/screen_ranking.csv) · [四档复测](draftlatch_local_tau_20261231_133441/tables/retest_ranking.csv) · [代码与复算](../deployment_variants/20261231/draftlatch_local_tau_20261231_133441/)

本地双 RTX 4090 的 fast 开发集实验共 4,736 条正式请求，另有 448 条资格检查。复测中 τ=0.47 相对 0.40 的综合解码收益为 **+0.310%**，配对 95% 区间为 [−1.520%, +2.270%]。部分 4B 计时有共卡干扰，保留默认值 0.40。

## 12 月 30 日 · DraftLatch Diagnosis V2 执行开销诊断

[诊断归档](draftlatch_diagnosis_v2_20261230_215401/) · [中文报告](draftlatch_diagnosis_v2_20261230_215401/REPORT.zh.md) · [四路开销分表](draftlatch_diagnosis_v2_20261230_215401/MEASUREMENTS.zh.md) · [CPU/GPU 时间线](draftlatch_diagnosis_v2_20261230_215401/timeline.html) · [复算记录](draftlatch_diagnosis_v2_20261230_215401/RECOMPUTE.txt)

本次开发题诊断共 504 条请求、82,252 个投机交付轮，另有 2 条独立探针。每次触发时，仅增加末枚计算的代价为 9B / 4B **9.103 / 10.684 μs**，仅等待末枚完成的代价为 **632.907 / 635.756 μs**。诊断结果与 [DL20556 正式主实验](draftlatch_single104_20261229_2330/) 分开统计。

## 12 月 26 日 · 单卡 P0-C 选深对照

[TAU40 与 Hibana-style、SVIP、Best Fixed 的对比](gdn_p0c_hibana_20261226_1132/) · [论文表格](gdn_p0c_hibana_20261226_1132/paper.pdf) · [统计区间](gdn_p0c_hibana_20261226_1132/P0_local_results/comparisons.csv) · [代码与复算](../deployment_variants/20261226/gdn_p0c_hibana_20261226_1132/)

单张 RTX 4090 完成 4,480 条正式请求。TAU40 相对同引擎 Hibana-style 的四基准等权解码增益为 **9B +7.327%、4B +7.782%**。

## 12 月 26 日 · Qwen3.5-9B 和 4B 正式主实验与动态选深机制

- [双卡正式主实验](gdn_formal_4090_20261225_135850/) · [八方法主表及 BanditSpec 附表](gdn_formal_4090_20261225_135850/paper.pdf) · [配对区间与分卡结果](gdn_formal_4090_20261225_135850/PAIRED.zh.md) · [实验代码](../deployment_variants/20261225/gdn_formal_4090_20261225_135850/)。冻结题单复测 8,064 条，TAU40 相对开发集选定的固定深度，四基准等权解码增益为 **9B +9.326%、4B +8.901%**。
- [单卡 P0-1 机制实验](gdn_p01_gpu0_20261225_2247/) · [同预算与自然生成结果](gdn_p01_gpu0_20261225_2247/P01_GPU0_Results/REPORT.md) · [实验代码](../deployment_variants/20261225/gdn_p01_gpu0_20261225_2247/)。独立统计 32 道已曝光开发题。在相同前缀和相同题内草稿预算下，TAU40 相对随机置换每轮平均多交付 **0.883～1.049** 枚 token。

## 12 月 25 日 · Qwen3.5-9B 和 4B 的窗口选深试跑与 TAU40 P1

- [单卡窗口试跑](gdn_window_pilot_gpu0_20261225_185945/) · [五法主表](gdn_window_pilot_gpu0_20261225_185945/GDN_Window_Pilot_Results/REPORT.md) · [480 条计时](gdn_window_pilot_gpu0_20261225_185945/GDN_Window_Pilot_Results/requests.csv)。四任务等权解码吞吐相对 Best Fixed 提高 **9B 8.859%、4B 7.829%**。本轮仅用 GPU 0，属于开发集小样本试跑。
- [双卡预测与开销实验](gdn_tau40_pred_cost_20261225_091236/) · [中文复核报告](gdn_tau40_pred_cost_20261225_091236/P1_review.zh.md) · [928 条计时](gdn_tau40_pred_cost_20261225_091236/TAU40_P1_Results/timings.csv)。序列置信度改善了连续接受预测，净吞吐增益尚未确认。固定轨迹下少做末次判断，每轮节省 **1.618～1.774 ms**。

## 12 月 25 日 · Qwen3.5-9B 和 4B 的 SPEED-Bench 独立留出实验

[实验索引](gdn_speed_tau40_holdout_20261225_121308/) · [中文报告](gdn_speed_tau40_holdout_20261225_121308/REPORT.zh.md) · [八方法主表](gdn_speed_tau40_holdout_20261225_121308/SPEED_TAU40_Results/REPORT.md) · [收益与区间](gdn_speed_tau40_holdout_20261225_121308/SPEED_TAU40_Results/effects.csv) · [代码与复算](../deployment_variants/20261225/gdn_speed_tau40_holdout_20261225_121308/)

高熵 `open_books` 8K、32K 各 32 题，共 1,024 条正式请求。896 条投机输出均与同卡新测 AR 逐 token 一致。TAU40 相对开发集选定固定深度的解码收益依次为 **9B +16.271%、+14.492%** 和 **4B +17.442%、+17.081%**，四个 98.75% 校正区间均高于零。

## 12 月 24 日 · Qwen3.5-9B 和 4B 的九档阈值敏感性

[实验索引](gdn_tau_sensitivity_20261224_234555/INDEX.md) · [中文主表](gdn_tau_sensitivity_20261224_234555/tables/REPORT.md) · [阈值差异与区间](gdn_tau_sensitivity_20261224_234555/SUPPLEMENT.zh.md) · [逐请求计时](gdn_tau_sensitivity_20261224_234555/paired_times.csv) · [代码与复算](../deployment_variants/20261224/gdn_tau_sensitivity_20261224_234555/)

两张 RTX 4090 共完成 960 条正式请求。四基准等权解码吞吐下，统一使用 τ = 0.40 比各模型九档中的观察最高点低 0.642%（9B）和 0.147%（4B）。每档每任务 8 个已曝光样本，结果用于探索。

## 12 月 24 日 · Qwen3.5-9B 和 4B 的 TAU40 四基准组件消融

[实验索引](gdn_tau40_4bench_20261224_1953/) · [中文报告](gdn_tau40_4bench_20261224_1953/REPORT.md) · [吞吐与逐轮指标](gdn_tau40_4bench_20261224_1953/tables/rates.csv) · [配对增益与区间](gdn_tau40_4bench_20261224_1953/tables/effects.csv) · [代码与复算](../deployment_variants/20261224/gdn_tau40_4bench_20261224_1953/)

双 RTX 4090 共完成 4,160 条新请求，3,328 条投机输出均与同卡普通解码逐 token 一致。按四基准等权汇总，动态预测相对静态曲线的解码增益为 **9B +12.209%、4B +12.233%**。统一停止相对同时关闭锁定和补齐的增益为 **9B +2.550%、4B +5.328%**。分母不同，两项不可相加。SPEED-Bench 使用已曝光开发题。

## 12 月 24 日 · Qwen3.5-9B 与 4B 的 TAU40 固定深度选型和新题复核

[实验索引](gdn_tau40_p1p2_20261224_1040/) · [中文报告](gdn_tau40_p1p2_20261224_1040/REPORT.md) · [论文表格](gdn_tau40_p1p2_20261224_1040/tables.pdf) · [六组结果](gdn_tau40_p1p2_20261224_1040/primary.csv) · [八方法数据](gdn_tau40_p1p2_20261224_1040/P2/stats/rates.csv) · [复算与部署](../deployment_variants/20261224/gdn_tau40_p1p2_20261224_1040/)

P1 扫描 Fixed-1～15 并冻结六个深度。P2 在 320 道新题或对话上比较八种方法。相对冻结固定深度，TAU40 在三个任务上的综合解码吞吐提升 **9B +7.215%、4B +6.123%**。两个阶段合计 9,408 条请求。

## 12 月 23–24 日 · Qwen3.5-9B 与 4B 的 TAU40 跨任务复测

[两轮结果](gdn_tau40_cross_task_20261223_2145/) · [中文报告](gdn_tau40_cross_task_20261223_2145/COMPARISON.md) · [论文表格](gdn_tau40_cross_task_20261223_2145/output/pdf/comparison.pdf) · [各方法对折外固定深度](gdn_tau40_cross_task_20261223_2145/repeat/vs_cv.csv) · [复算](gdn_tau40_cross_task_20261223_2145/REPRODUCE.md) · [实验代码](../deployment_variants/20261223/gdn_tau40_cross_task_20261223_2145/)

MT-Bench、GSM8K 和 HumanEval 各测 15 种方法。两轮各 2,880 条请求，复测沿用首轮题目和方法顺序。TAU40 相对折外固定深度的复测解码收益为 **9B +5.924%～+7.924%**、**4B +3.271%～+4.244%**。4B 在 HumanEval 上的端到端收益区间跨零。

## 12 月 23 日 · Qwen3.5-9B 与 4B 的 P1 定价对照和 P2 组件复核

[中文报告](gdn_p1_p2_20261223_1846_r2/REPORT.md) · [论文表格](gdn_p1_p2_20261223_1846_r2/paper.pdf) · [512 条正式记录](gdn_p1_p2_20261223_1846_r2/) · [配对收益与置信区间](gdn_p1_p2_20261223_1846_r2/tables/effects.csv) · [复算说明](gdn_p1_p2_20261223_1846_r2/REPRODUCE.md) · [实验代码](../deployment_variants/20261223/gdn_p1_p2_20261223_1846_r2/)

在 32 道已曝光开发题上，统一边际价格 0.4 的 TAU40 相对同算子 M1，9B 和 4B 的综合解码吞吐分别提升 **0.465%** 和 **0.537%**。P2 在统一价格下分别复核动态预测、提前锁定和一步补齐。两阶段各 256 条请求，全部与同卡普通解码逐 token 一致。

## 12 月 23 日 · Qwen3.5-9B 与 4B 的自适应 MTP 组件消融

[中文报告](gdn_ablation384_20261223_1607/REPORT.md) · [英文论文表格](gdn_ablation384_20261223_1607/paper.pdf) · [384 条逐题结果](gdn_ablation384_20261223_1607/receipts_384.csv) · [配对统计](gdn_ablation384_20261223_1607/check_effects.csv) · [复算说明](gdn_ablation384_20261223_1607/REPRODUCE.md) · [实验代码](../deployment_variants/20261223/gdn_ablation384_20261223_1607/)

在同一批 32 道开发题上完成 384 次自然生成，全部与各自同卡的普通解码逐 token 一致。相对保留相同判断路径的静态预测，动态预测使 9B、4B 综合解码吞吐分别提升 **18.577%** 和 **17.230%**。提前锁定和一步补齐均有正收益。硬件定价未超过历史 0.4 阈值，4B 改用专属价格后吞吐下降 1.888%。

## 12 月 23 日 · Qwen3.5-4B 自适应 MTP 全深度复核

[中文报告](gdn_4b_512_20261223_1354/REPORT.md) · [论文六表](gdn_4b_512_20261223_1354/tables/paper/tables.pdf) · [逐题结果](gdn_4b_512_20261223_1354/data/4B/requests.csv) · [复算说明](gdn_4b_512_20261223_1354/REPRODUCE.md) · [实验代码](../deployment_variants/20261223/gdn_4b_512_20261223_1354/)

在 32 道开发题上补测 512 条，合并历史 224 条后，704 条投机输出均与同卡普通解码逐 token 一致。沿用 9B 价格的 C5-11 对 Fixed-1～15 四折折外基线的综合解码收益为 **+15.879%**（95% 区间 +13.105%～+23.836%），端到端收益为 **+13.545%**。24 条独立复测显示解码速率有 −0.801% 的跨批偏移，8K 下两套定价的差距暂不能判定。

## 12 月 21 日 · Qwen3.5-4B 自适应 MTP 扩大复核

[中文报告](gdn_4b_m1_32_20261221_2314/REPORT.md) · [逐题配对](gdn_4b_m1_32_20261221_2314/tables/4B/paired.csv) · [4B 与 9B 同题对照](gdn_4b_m1_32_20261221_2314/tables/scale_comparison.csv) · [CPU 复算](gdn_4b_m1_32_20261221_2314/REPRODUCE.md) · [实验代码](../deployment_variants/20261221/gdn_4b_m1_32_20261221_2314/)

在 32 道开发题、224 条自然生成请求中，沿用 9B 参数的 C5-11 相对 SVIP 的综合解码吞吐提升 **5.709%**（95% 区间为 4.612%～7.067%），相对四档折外固定深度提升 **15.387%**。192 条投机输出均与同卡普通解码逐 token 一致。4B 的固定深度比较仅覆盖各组预设的四档。

## 12 月 21 日 · Qwen3.5-4B 自适应 MTP 迁移

[中文报告](gdn_4b_transfer_20261221_2040/REPORT.md) · [双卡吞吐](gdn_4b_transfer_20261221_2040/T5_adaptive.csv) · [逐题配对](gdn_4b_transfer_20261221_2040/T7_paired.csv) · [代码与复算](../deployment_variants/20261221/gdn_4b_transfer_20261221_2040/)

双 RTX 4090 共完成 192 次自然生成，168 次投机输出与同卡普通解码逐 token 一致。8 道换题复核中，相对初筛冻结的分组最佳固定深度，直接迁移 9B 的 C5-11 提升 **6.735%**，按 4B 成本重新定价后提升 **5.303%**。两项均为开发集综合解码吞吐增益。

## 12 月 21 日 · Ling-3.0-tiny 原生 MTP 训练与评估

| 实验 | 公开数据与覆盖范围 |
|---|---|
| [R8 选深快测与换题复核](kda_r8_quick_qs446_first/REPORT.md) | [44 组初筛](kda_r8_quick_qs446_first/screen/SPEED.md)共 352 次请求，[换题复核](kda_r8_quick_qs446_first/confirm/summary.md)共 48 次。相对原生固定 3 枚，S1a100 的综合解码收益从 +1.878% 变为 −0.002%，D 从 +1.531% 变为 −0.194%。[代码与复算](../deployment_variants/20261221/kda_r8_quick_qs446_first/) |
| [R8 自适应选深 P4.1–P4.2](kda_r8_p41_p42_20261221_0949/REPORT.md) | 246 个同前缀起点，864 次自然生成。自适应 C3 相对原生固定 3 枚的解码吞吐在主卡下降 1.345%，在复核卡下降 1.131%。[配对区间](kda_r8_p41_p42_20261221_0949/T8.csv) · [代码与复算](../deployment_variants/20261221/README.md) |
| [递归训练消融](kda_fastmtp_ablation_20261220_1848/REPORT.md) | 34 次训练，738 条同前缀记录，1,440 条自然生成计时。[四折结果](kda_fastmtp_ablation_20261220_1848/crossfit.csv) |
| [四步递归训练](kda_fastmtp_20261220_1633/REPORT.md) | 738 条同前缀记录，960 条自然生成计时，492 个离线回放起点。[速度表](kda_fastmtp_20261220_1633/speed_summary.csv) |
| [四种草稿头](kda_draft_quality_20261220_1429/README.md) | 984 条候选链与分层配对区间 |
| [七方法对照](kda_mtp_baselines_20261220_1117/README.md) | 已暂停，1,243 条封存记录，168 组完整配对 |
| [P3.3a 第三枚追加](kda_mtp_p33a_overnight_20261219_2258/README.md) | 124 个起点的离线决策复核，缺完整 GPU 记录 |

[训练、评测代码和 CPU 复算](../deployment_variants/20261220/README.md)
<!-- end-ling-20261220 -->

[12 月 19 日 Ling-3.0-tiny 首枚早停与第三枚追加的 2×2 消融（KDA P3.2d）](kda_mtp_p32d_joint_20261219_2045/README.md) · [中文报告](kda_mtp_p32d_joint_20261219_2045/REPORT.md) · [五张实验表](kda_mtp_p32d_joint_20261219_2045/TABLES.md) · [同前缀回放](kda_mtp_p32d_joint_20261219_2045/T1_replay.csv) · [32K 自然生成](kda_mtp_p32d_joint_20261219_2045/T2_32K.csv) · [配对区间](kda_mtp_p32d_joint_20261219_2045/T5_32K.csv) · [代码与复算](../deployment_variants/20261219/kda_mtp_p32d_joint_20261219_2045/README.md)

[12 月 19 日 Ling-3.0-tiny 自适应 MTP 执行优化与闭环验证（KDA P3.2b–P3.2c）](kda_mtp_p32b_execution_20261219_1836/README.md) · [中文报告](kda_mtp_p32b_execution_20261219_1836/REPORT.md) · [九张实验表](kda_mtp_p32b_execution_20261219_1836/TABLES.md) · [同前缀复测](kda_mtp_p32b_execution_20261219_1836/T7_replay.csv) · [32K 自然生成](kda_mtp_p32b_execution_20261219_1836/T8_online.csv) · [历史反馈复核](kda_mtp_p32b_execution_20261219_1836/history_feedback.csv) · [代码与复算](../deployment_variants/20261219/kda_mtp_p32b_execution_20261219_1836/README.md)

[12 月 19 日 Ling-3.0-tiny 短链自适应 MTP（KDA P3.2a）](kda_mtp_p32a_short_chain_20261219_1743/README.md) · [中文报告](kda_mtp_p32a_short_chain_20261219_1743/REPORT.md) · [九张实验表](kda_mtp_p32a_short_chain_20261219_1743/TABLES.md) · [同前缀配对吞吐](kda_mtp_p32a_short_chain_20261219_1743/T7_pairs.csv) · [控制器实测开销](kda_mtp_p32a_short_chain_20261219_1743/T8_overhead.csv) · [代码与复算](../deployment_variants/20261219/kda_mtp_p32a_short_chain_20261219_1743/README.md)

[12 月 19 日 Ling-3.0-tiny 自适应 MTP（KDA P3.0–P3.1）](kda_mtp_p3_adaptive_pilot_20261219_1424/README.md) · [中文报告](kda_mtp_p3_adaptive_pilot_20261219_1424/REPORT.md) · [解码吞吐](kda_mtp_p3_adaptive_pilot_20261219_1424/T1_throughput.csv) · [配对区间](kda_mtp_p3_adaptive_pilot_20261219_1424/T6_pairs.csv) · [384 条逐请求记录](kda_mtp_p3_adaptive_pilot_20261219_1424/requests.csv) · [代码与复算](../deployment_variants/20261219/kda_mtp_p3_adaptive_pilot_20261219_1424/README.md)

[12 月 19 日 Qwen3.5-9B 自适应 MTP 跨熵对照（GDN P1）](gdn_mtp_p1_20261218_1557/README.md) · [中文报告](gdn_mtp_p1_20261218_1557/REPORT.md) · [七张实验表](gdn_mtp_p1_20261218_1557/tables/TABLES.md) · [7,168 条逐请求记录](gdn_mtp_p1_20261218_1557/tables/cases.csv) · [复算方法](gdn_mtp_p1_20261218_1557/tools/README.md)

[12 月 19 日 Ling-3.0-tiny 草稿延伸与深度复验（P2.6–P2.7）](kda_mtp_p26_p27_20261219_1012/README.md) · [完整报告](kda_mtp_p26_p27_20261219_1012/REPORT.md) · [固定深度](kda_mtp_p26_p27_20261219_1012/T4_natural.csv) · [同前缀上限](kda_mtp_p26_p27_20261219_1012/T6_bounds.csv) · [代码与复算](../deployment_variants/20261219/kda_mtp_p26_p27_20261219_1012/README.md)

[12 月 19 日 Ling-3.0-tiny KDA 原生 MTP 深度实验（P2.1–P2.5）](kda_mtp_p2_20261218_2126/SUMMARY.md) · [完整报告](kda_mtp_p2_20261218_2126/REPORT.md) · [固定深度](kda_mtp_p2_20261218_2126/T3.csv) · [同前缀上限](kda_mtp_p2_20261218_2126/T5.csv) · [代码与复算](../deployment_variants/20261218/kda_mtp_p2_20261218_2126/README.md)

[12 月 18 日 Qwen3.5-9B 自适应 MTP 数值一致性复验（P0）](gdn_mtp_p0_20261218_1055/REPORT.md) · [512 条逐题记录](gdn_mtp_p0_20261218_1055/panel_pairs.csv) · [算子消融](gdn_mtp_p0_20261218_1055/diagnostics.md) · [代码与复算](../deployment_variants/20261218/gdn_mtp_p0_20261218_1055/README.md)

[12 月 18 日 Qwen3.5-9B 自适应 MTP 组件选型](gdn_mtp_component_selection_20261217_2025/REPORT.md) · [C9-11 重复率与数值分叉审计](gdn_mtp_component_selection_20261217_2025/repetition_audit/AUDIT.md) · [逐题配对与复算](gdn_mtp_component_selection_20261217_2025/README.md) · [实验代码](../deployment_variants/20261217/gdn_mtp_component_selection_20261217_2025/README.md)

[12 月 17 日 Utility-v3 与 SVIP 决策对照](gdn_mtp_v3_decision_audit_20261217_1031/REPORT.md) · [逐题配对](gdn_mtp_v3_decision_audit_20261217_1031/prompt_pairs.csv) · [脱敏数据复算](gdn_mtp_v3_decision_audit_20261217_1031/REPRODUCE.md) · [实验代码](../deployment_variants/20261217/gdn_mtp_v3_decision_audit_20261217_1031/README.md)

[12 月 17 日 Utility-v3 多轨迹试点](gdn_mtp_v3_multiref_20261216_2140/README.md) · [中文报告](gdn_mtp_v3_multiref_20261216_2140/REPORT.md) · [逐请求与配对复算](../deployment_variants/20261216/gdn_mtp_v3_multiref_20261216_2140/README.md)

[12 月 16 日 Utility-v3 组件消融](gdn_mtp_v3_component_ablation_20261216/README.md) · [中文报告](gdn_mtp_v3_component_ablation_20261216/REPORT.md) · [CPU 回放候选](gdn_mtp_v3_component_ablation_20261216/11_candidates.csv)

[12 月 16 日 Utility-v3 三轮最终结果](gdn_mtp_utility_v3/final_20261216/README.md) · [8,064 条逐请求记录](gdn_mtp_utility_v3/final_20261216/requests.csv) · [配对统计](gdn_mtp_utility_v3/final_20261216/paired.csv) · [完整报告与图表](gdn_mtp_utility_v3/final_20261216/report/REPORT.md)

[12 月 16 日 Utility-v3 阶段结果](gdn_mtp_utility_v3/progress_20261216/README.md) · [7,168 条逐请求记录](gdn_mtp_utility_v3/progress_20261216/requests.csv) · [吞吐](gdn_mtp_utility_v3/progress_20261216/performance.csv) · [配对](gdn_mtp_utility_v3/progress_20261216/paired.csv) · [间隔消融](gdn_mtp_utility_v3/progress_20261216/contrast.csv)

[Utility-v3 开发与核心首轮](gdn_mtp_utility_v3/README.md) · [V3 首轮逐请求](gdn_mtp_utility_v3/core_r0/requests.csv) · [Utility-v4 正式报告](gdn_mtp_target_feedback_v4/README.md) · [V4 正式逐请求](gdn_mtp_target_feedback_v4/test/requests.csv) · [复算](../deployment_variants/20261215/README.md)

[2026-12-15 自适应 MTP 双卡结果](gdn_mtp_cost_aware_extended/final_20261215/README.md) · [全部策略对比](gdn_mtp_cost_aware_extended/final_20261215/methods.csv) · [详细报告](gdn_mtp_cost_aware_extended/final_20261215/REPORT.md) · [复算与运行代码](../deployment_variants/20261213/gdn_mtp_cost_aware_extended/dual/README.md)

[2026-12-14 成本感知 MTP](gdn_mtp_cost_aware_extended/README.md) · [线上逐请求记录](gdn_mtp_cost_aware_extended/prior/timing.csv) · [扫描与交叉回放的复算脚本](gdn_mtp_cost_aware_extended/verify.py)

[2026-12-13 实验索引](release-20261213.md) · [自适应 MTP 首轮](gdn_mtp_early_decision/REPORT.md) · [LiveCodeBench 完整 FP32 评分](table1_gpqa_livecodebench/gdn_fp_20261213/README.md)

这份索引以 AIME26 Canonical30 的逐题冻结评分和双 4090 的闭合计时为主。主表与历史档案共享运行索引，每个配置以独立的 run_id 表示。

- [2026-12-08 代码与结果更新](release-20261208.md)
- [运行配置与来源](runs.jsonl) · [题号、长度与 prompt 哈希](protocols/aime26_inputs.json) · [证据哈希与核验口径](protocols/evidence.json)
- [正式逐题分数](aime26_cases.csv) · [可复算的总分、按 seed、共同题次、救回与退化](summary.json)
- [双 4090 强制定长计时](long_decode/README.md) · [原始窗口端点](long_decode/windows.jsonl)
- [历史结果](archive/README.md) · [RULER 128K C/D](ruler_128k/README.md)
- [KDA 固定轨迹 FP32 / LeapQuant W16 配对](kda_fp32_leapquant_profile/README.md) · [KDA SPEED-Bench C/D/E/F](kda_rift_speedbench/README.md)
- [KDA LeapQuant W16 直接读出三路配对](kda_w16_readout/README.md)
- [KDA SPEED-Bench 32K KV-only DIRECT_F 与普通解码](kda_kvonly_prefill/README.md)
- [KDA SPEED-Bench 32K 草稿 KV 四档预算与完整实验表](kda_draft_budget_1024/README.md) · [原九组实验](kda_draft_budget_ablation/README.md)
- [GDN LeapQuant W16 · A/B/D 的 180 条正式评分](gdn_leapquant_abd/README.md)
- [RTX PRO 6000 上的 GDN 4K 普通解码 · FP32 与 LeapQuant](gdn_pro6000_4k/README.md)
- [RTX PRO 6000 上的 KDA 4K 普通解码 · FP32、旧 W16 与 TileLang 直接读出](kda_pro6000_4k_tilelang/README.md)
- [RTX PRO 6000 上的 GDN / KDA 1K 前缀状态快照显存](pro6000_prefix_memory/README.md)
- [GDN FP32 ReplaySSM · GSM8K、单层状态和 8K／32K 草稿窗口](gdn_replay_motivation/README.md)
- [AIME26 Table 1 · 三个 seed 的早期六组和新版 LeapQuant 投机](aime26_table1_20261211/README.md)
- [GPQA Diamond 和 LiveCodeBench · 2026-12-11 三组普通解码](table1_gpqa_livecodebench/ordinary3_20261211/README.md)
- [源码、原始与发布版 SHA 和复现入口](../deployment_variants/20261205/README.md)

## Ling-3.0-tiny / KDA 256K

总上下文 262,144，输出预算扣除 prompt 和 512 个预留 token。种子 1 和 2，每个配置至多 60 个题次。FP 是同协议重新运行的 FP32 recurrent state。A、B、C、D 表示同一原坐标的 LeapQuant rank-4 W16 目标，草稿策略不同。独立的原生 R128 W16 使用按行最大绝对值量化。

| 配置 | 正确 / 已评分 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| FP 同协议复跑 | 47/60 | 25/30 | 22/30 |
| LeapQuant 普通解码（A） | 46/60 | 21/30 | 25/30 |
| LeapQuant 完整历史 NEXTN（B） | 43/60 | 21/30 | 22/30 |
| LeapQuant 最近 4,096（C） | 45/60 | 23/30 | 22/30 |
| LeapQuant 动态 RIFT（D） | 45/60 | 23/30 | 22/30 |
| 原生 R128 W16，3090 实测子集 | 15/30 | 10/22 | 5/8 |

FP 与 LeapQuant A 的 60 个配对中，A 独对 4 个，FP 独对 5 个。C 和 D 各有 3 个对方未答对的题次。3090 原生组包含优先重测的题次，和其他配置比较时使用它的 30 个实际题次。同题同 seed 的 FP 为 22/30，LeapQuant A 为 20/30，B 为 18/30，C、D 各为 20/30。该子集还涉及不同设备及运行路径。

## Qwen3.5-9B / GDN W16

正式配置使用最多 81,920 个新 token，总容量 82,432。表中的 B/C/D 使用 C128 W16 的目标状态。

| 配置 | 正确 / 已评分 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| FP 参考，原混合精度面板 | 52/60 | 25/30 | 27/30 |
| 0A 原生 C128 W16 普通解码 | 52/60 | 26/30 | 26/30 |
| 0B K-Hadamard C128 W16 | 45/60 | 23/30 | 22/30 |
| B 完整历史 NEXTN | 49/60 | 26/30 | 23/30 |
| C 最近 4,096 | 50/60 | 25/30 | 25/30 |
| D 动态 RIFT | 49/60 | 23/30 | 26/30 |

0F 在正式作答前的 KV 容量检查未通过。FP 的输入、评分和容量与 W16 表一致，运行入口可能不同。0B 的逐题数据保存在历史目录，参与同协议配对。

## 用公开文件复算

```bash
python3 tools/summarize_results.py --output /tmp/gdn-kda-summary.json
cmp /tmp/gdn-kda-summary.json results/summary.json
```

`scored` 需要可用的独立评分，`pending_score` 表示已见到生成结果且评分未落盘，`failed` 表示存在失败凭据，`unverified` 表示评分链无法核对。长度截断单独记录，已实际评分的截断仍计入评分分母。空白字段表示缺少可核实记录。未观察到的题次不在 CSV 中，也不进入分母。每个 run_id 的题号和 seed 唯一。

同一比较组先核对目标 checkpoint、上下文、采样与评分协议。复算时逐条检查题号、seed、prompt 哈希与长度、输出上限、评分器和 gold 哈希。可配对意味着这些条件得到核对。推理入口、GPU 型号与状态量化仍可能不同。历史 FP 256K HTTP 仅有 seed 1，单独归档。

主要结果由原始 result、validated 与 score 的结果哈希交叉校验得到，适用时复查输出 token 哈希。历史控制组的来源层级标为逐题归档凭据。题面、答案、模型权重和生成轨迹由原实验资产提供。
