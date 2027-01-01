# GDN 与 KDA 的固定 Hadamard 混合精度写回

## 2027 年 1 月 1 日 · DraftLatch Table 2 组件消融

[结果与复核包](results/draftlatch_table2_4090_20270101_171938/) · [中文报告](results/draftlatch_table2_4090_20270101_171938/review/REPORT.zh.md) · [Table 2 PDF](results/draftlatch_table2_4090_20270101_171938/review/Table2.pdf) · [实验代码与复算](deployment_variants/20270101/draftlatch_table2_4090_20270101_171938/)

五任务等权解码吞吐相对 Static-5 提升 **9B 14.017%、4B 15.544%**，相对 Stepwise 提升 **0.454%、2.068%**。普通 RTX 4090 新测 1,536 条，另复用 2,048 条历史计时，仅合并相对变化。


## 2027 年 1 月 1 日 · DraftLatch 八方法吞吐对比

[实测结果](results/draftlatch_dl8_4090_20270101_095500/) · [中文报告](results/draftlatch_dl8_4090_20270101_095500/REPORT.zh.md) · [八方法吞吐表](results/draftlatch_dl8_4090_20270101_095500/八方法吞吐对照.csv) · [代码与复算](deployment_variants/20270101/draftlatch_dl8_4090_20270101_095500/)

相对开发集选定的 Fixed-2，DraftLatch 在 RoleBench 上分别慢 0.595% 和 1.166%，在 Arena-Hard v2 创意写作上分别快 3.298% 和 3.448%（9B、4B）。两任务等权解码吞吐相对 SVIP 提升 **4.081% 和 5.796%**。

## 2027 年 1 月 1 日 · DraftLatch 对 SVIP 的三任务吞吐验证

[实测结果](results/draftlatch_bench4090_20270101_013045/) · [中文复核报告](results/draftlatch_bench4090_20270101_013045/实测复核.md) · [留题增益与区间](results/draftlatch_bench4090_20270101_013045/share/02_holdout_effects.csv) · [代码与复算](deployment_variants/20270101/draftlatch_bench4090_20270101_013045/)

RoleBench、LongFact-Concepts 和 Arena-Hard v2 创意写作共完成 2,124 条测速。留题三任务等权几何平均解码增益为 **9B +3.481%、4B +5.708%**。六项校正区间均高于零。

## 12 月 31 日 · DraftLatch 9B 与 4B 的 τ 扫描

[结果与校验](results/draftlatch_local_tau_20261231_133441/) · [中文报告](results/draftlatch_local_tau_20261231_133441/REPORT.zh.md) · [25 档初筛](results/draftlatch_local_tau_20261231_133441/tables/screen_ranking.csv) · [四档复测](results/draftlatch_local_tau_20261231_133441/tables/retest_ranking.csv) · [代码与复算](deployment_variants/20261231/draftlatch_local_tau_20261231_133441/)

本地双 RTX 4090 的 fast 开发集实验共 4,736 条正式请求，另有 448 条资格检查。复测中 τ=0.47 相对 0.40 的综合解码收益为 **+0.310%**，配对 95% 区间为 [−1.520%, +2.270%]。部分 4B 计时有共卡干扰，保留默认值 0.40。

## 12 月 30 日 · DraftLatch Diagnosis V2 执行开销诊断

[诊断归档](results/draftlatch_diagnosis_v2_20261230_215401/) · [中文报告](results/draftlatch_diagnosis_v2_20261230_215401/REPORT.zh.md) · [四路开销分表](results/draftlatch_diagnosis_v2_20261230_215401/MEASUREMENTS.zh.md) · [CPU/GPU 时间线](results/draftlatch_diagnosis_v2_20261230_215401/timeline.html) · [复算记录](results/draftlatch_diagnosis_v2_20261230_215401/RECOMPUTE.txt)

本次开发题诊断共 504 条请求、82,252 个投机交付轮，另有 2 条独立探针。每次触发时，仅增加末枚计算的代价为 9B / 4B **9.103 / 10.684 μs**，仅等待末枚完成的代价为 **632.907 / 635.756 μs**。诊断结果与 [DL20556 正式主实验](results/draftlatch_single104_20261229_2330/) 分开统计。

## 12 月 30 日 · DraftLatch single104 双 RTX 4090 D 实测

[中文报告与八方法表](results/draftlatch_single104_20261229_2330/REPORT.zh.md) · [逐请求数据与复算](results/draftlatch_single104_20261229_2330/) · [同题开销与时间线](results/draftlatch_svip_diagnostics_20261230/) · [最终评分](results/draftlatch_single104_20261229_2330/quality.csv) · [39 题补判明细](results/draftlatch_single104_20261229_2330/HumanEval_new39.csv) · [最终结果包](results/DL20556_Final.zip)

两卡共 **20,556 条正式请求**，另有 464 条资格。9B 和 4B 的综合解码吞吐相对开发集最佳固定深度分别提升 **9.723% 和 9.346%**，相对 SVIP 分别提升 **1.696% 和 3.010%**。GPU 队列与任务质量评分均已通过核验。普通 RTX 4090 的执行诊断单独列出。

**2,966 对质量输出逐 token 一致，全部判分完成。** 本批 A1 与 single104 在同一模型上取得相同分数。HumanEval 新补判了 9B 的 18 题和 4B 的 21 题。

| 模型 | GSM8K Accuracy | HumanEval chat pass@1 |
|---|---:|---:|
| Qwen3.5-9B | 1,161/1,319（88.021%） | 137/164（83.537%） |
| Qwen3.5-4B | 1,136/1,319（86.126%） | 125/164（76.220%） |

[补判前的历史包](results/DraftLatch_DL20556_GPU_checked.zip) 保留当时的评分进度和独立执行诊断。最终评分以 [DL20556_Final.zip](results/DL20556_Final.zip) 为准。

## 12 月 30 日 · DraftLatch 双 RTX 4090 补测

[结果与限制](results/draftlatch_p0_20261229_183729/) · [中文报告](results/draftlatch_p0_20261229_183729/DraftLatch_P0_Results/REPORT.zh.md) · [实验代码](deployment_variants/20261229/draftlatch_p0_20261229_183729/) · [脱敏结果包](results/draftlatch_p0_20261229_183729/DraftLatch_P0_Results.zip)

9B 和 4B 各完成 1,812 条请求。SPEED-Bench 8K、32K 四组中，动态上限 15 相对开发集冻结固定深度的解码增益为 **14.637%～18.326%**。原冻结头的单目标与多目标方案在 128 个模型与输入配对中选深轨迹全部一致。4B 的外部活动重叠标记随结果保留。

## 12 月 29 日 · DraftLatch 的固定五枚接受预测

[中文报告](results/draftlatch_dap_fixed5_20261229_1521/DAP_FixedTarget5_Results/REPORT.zh.md) · [预测曲线](results/draftlatch_dap_fixed5_20261229_1521/DAP_FixedTarget5_Results/figure_dap_dynamic.pdf) · [论文表格](results/draftlatch_dap_fixed5_20261229_1521/DAP_FixedTarget5_Results/table_dap_dynamic.tex) · [分析与复算代码](results/draftlatch_dap_fixed5_20261229_1521/DAP_FixedTarget5_Results/) · [脱敏结果包](results/draftlatch_dap_fixed5_20261229_1521/DAP_FixedTarget5_Results.zip)

在 SPEED-Bench 的 32 道已曝光开发题上，Qwen3.5-9B 和 4B 共保留 **22,651 个有效轮次**。始终预测前五枚草稿能否连续被接受。观察从 1 枚增加至 4 枚时，四组 AUROC 均逐步提高，累计提高 0.056–0.079，Brier 分数均逐步下降，累计下降 0.074–0.090。该分析只衡量预测质量。

## 12 月 27 日 · 四张 RTX 4090 的 Snapshot、ReplaySSM 与 TAU40 实验

[阶段汇总](results/gdn_p0_batch_20261227_1020/) · [全表](results/gdn_p0_batch_20261227_1020/TABLES.md) · [批量选深分析](results/gdn_p0_batch_20261227_1020/ANALYSIS.zh.md) · [复算代码](deployment_variants/20261227/gdn_p0_batch_20261227_1020/)

已归档上海单请求 P0-A/B、本地 4B 多请求完整结果和上海 9B 固定 3 枚对照。9B 开发扫描快照包含双卡已配齐的 97 个组合，正式多请求自适应对照待验收。

## 12 月 27 日 · Qwen3.5-9B 和 4B 的 2,048 token 任务质量复测

[质量主表](results/gdn_quality_dual2048_20261226_2229/) · [论文 PDF](results/gdn_quality_dual2048_20261226_2229/delivered/paper.pdf) · [代码与独立复算](deployment_variants/20261226/gdn_quality_dual2048_20261226_2229/)

GSM8K 与 HumanEval 共 11,864 次正式生成。Fixed 和 TAU40 的 **5,932/5,932** 次投机输出均与同卡 aligned2 普通解码逐 token 一致。原版普通解码与 aligned2 的四组配对差值及区间另列。

## 12 月 26 日 · 单卡 P0-C 选深对照

[TAU40 与 Hibana-style、SVIP、Best Fixed 的对比](results/gdn_p0c_hibana_20261226_1132/) · [论文表格](results/gdn_p0c_hibana_20261226_1132/paper.pdf) · [统计区间](results/gdn_p0c_hibana_20261226_1132/P0_local_results/comparisons.csv) · [代码与复算](deployment_variants/20261226/gdn_p0c_hibana_20261226_1132/)

单张 RTX 4090 完成 4,480 条正式请求。TAU40 相对同引擎 Hibana-style 的四基准等权解码增益为 **9B +7.327%、4B +7.782%**。

## 12 月 26 日 · Qwen3.5-9B 和 4B 正式主实验与动态选深机制

- [双卡正式主实验](results/gdn_formal_4090_20261225_135850/) · [八方法主表及 BanditSpec 附表](results/gdn_formal_4090_20261225_135850/paper.pdf) · [配对区间与分卡结果](results/gdn_formal_4090_20261225_135850/PAIRED.zh.md) · [实验代码](deployment_variants/20261225/gdn_formal_4090_20261225_135850/)。冻结题单复测 8,064 条，TAU40 相对开发集选定的固定深度，四基准等权解码增益为 **9B +9.326%、4B +8.901%**。
- [单卡 P0-1 机制实验](results/gdn_p01_gpu0_20261225_2247/) · [同预算与自然生成结果](results/gdn_p01_gpu0_20261225_2247/P01_GPU0_Results/REPORT.md) · [实验代码](deployment_variants/20261225/gdn_p01_gpu0_20261225_2247/)。独立统计 32 道已曝光开发题。在相同前缀和相同题内草稿预算下，TAU40 相对随机置换每轮平均多交付 **0.883～1.049** 枚 token。

## 12 月 25 日 · Qwen3.5-9B 和 4B 的窗口选深试跑与 TAU40 P1

- [单卡窗口试跑](results/gdn_window_pilot_gpu0_20261225_185945/) · [五法主表](results/gdn_window_pilot_gpu0_20261225_185945/GDN_Window_Pilot_Results/REPORT.md) · [480 条计时](results/gdn_window_pilot_gpu0_20261225_185945/GDN_Window_Pilot_Results/requests.csv)。四任务等权解码吞吐相对 Best Fixed 提高 **9B 8.859%、4B 7.829%**。本轮仅用 GPU 0，属于开发集小样本试跑。
- [双卡预测与开销实验](results/gdn_tau40_pred_cost_20261225_091236/) · [中文复核报告](results/gdn_tau40_pred_cost_20261225_091236/P1_review.zh.md) · [928 条计时](results/gdn_tau40_pred_cost_20261225_091236/TAU40_P1_Results/timings.csv)。序列置信度改善了连续接受预测，净吞吐增益尚未确认。固定轨迹下少做末次判断，每轮节省 **1.618～1.774 ms**。

## 12 月 25 日 · Qwen3.5-9B 和 4B 的 SPEED-Bench 独立留出实验

[实验索引](results/gdn_speed_tau40_holdout_20261225_121308/) · [中文报告](results/gdn_speed_tau40_holdout_20261225_121308/REPORT.zh.md) · [八方法主表](results/gdn_speed_tau40_holdout_20261225_121308/SPEED_TAU40_Results/REPORT.md) · [收益与区间](results/gdn_speed_tau40_holdout_20261225_121308/SPEED_TAU40_Results/effects.csv) · [代码与复算](deployment_variants/20261225/gdn_speed_tau40_holdout_20261225_121308/)

高熵 `open_books` 8K、32K 各 32 题，共 1,024 条正式请求。896 条投机输出均与同卡新测 AR 逐 token 一致。TAU40 相对开发集选定固定深度的解码收益依次为 **9B +16.271%、+14.492%** 和 **4B +17.442%、+17.081%**，四个 98.75% 校正区间均高于零。

## 12 月 24 日 · Qwen3.5-9B 和 4B 的九档阈值敏感性

[实验索引](results/gdn_tau_sensitivity_20261224_234555/INDEX.md) · [中文主表](results/gdn_tau_sensitivity_20261224_234555/tables/REPORT.md) · [阈值差异与区间](results/gdn_tau_sensitivity_20261224_234555/SUPPLEMENT.zh.md) · [逐请求计时](results/gdn_tau_sensitivity_20261224_234555/paired_times.csv) · [代码与复算](deployment_variants/20261224/gdn_tau_sensitivity_20261224_234555/)

两张 RTX 4090 共完成 960 条正式请求。四基准等权解码吞吐下，统一使用 τ = 0.40 比各模型九档中的观察最高点低 0.642%（9B）和 0.147%（4B）。每档每任务 8 个已曝光样本，结果用于探索。

## 12 月 24 日 · Qwen3.5-9B 和 4B 的 TAU40 四基准组件消融

[实验索引](results/gdn_tau40_4bench_20261224_1953/) · [中文报告](results/gdn_tau40_4bench_20261224_1953/REPORT.md) · [吞吐与逐轮指标](results/gdn_tau40_4bench_20261224_1953/tables/rates.csv) · [配对增益与区间](results/gdn_tau40_4bench_20261224_1953/tables/effects.csv) · [代码与复算](deployment_variants/20261224/gdn_tau40_4bench_20261224_1953/)

双 RTX 4090 共完成 4,160 条新请求，3,328 条投机输出均与同卡普通解码逐 token 一致。按四基准等权汇总，动态预测相对静态曲线的解码增益为 **9B +12.209%、4B +12.233%**。统一停止相对同时关闭锁定和补齐的增益为 **9B +2.550%、4B +5.328%**。分母不同，两项不可相加。SPEED-Bench 使用已曝光开发题。

## 12 月 24 日 · Qwen3.5-9B 与 4B 的 TAU40 固定深度选型和新题复核

[实验索引](results/gdn_tau40_p1p2_20261224_1040/) · [中文报告](results/gdn_tau40_p1p2_20261224_1040/REPORT.md) · [论文表格](results/gdn_tau40_p1p2_20261224_1040/tables.pdf) · [六组结果](results/gdn_tau40_p1p2_20261224_1040/primary.csv) · [八方法数据](results/gdn_tau40_p1p2_20261224_1040/P2/stats/rates.csv) · [复算与部署](deployment_variants/20261224/gdn_tau40_p1p2_20261224_1040/)

P1 扫描 Fixed-1～15 并冻结六个深度。P2 在 320 道新题或对话上比较八种方法。相对冻结固定深度，TAU40 在三个任务上的综合解码吞吐提升 **9B +7.215%、4B +6.123%**。两个阶段合计 9,408 条请求。

## 12 月 23–24 日 · Qwen3.5-9B 与 4B 的 TAU40 跨任务复测

[两轮结果](results/gdn_tau40_cross_task_20261223_2145/) · [中文报告](results/gdn_tau40_cross_task_20261223_2145/COMPARISON.md) · [论文表格](results/gdn_tau40_cross_task_20261223_2145/output/pdf/comparison.pdf) · [各方法对折外固定深度](results/gdn_tau40_cross_task_20261223_2145/repeat/vs_cv.csv) · [复算](results/gdn_tau40_cross_task_20261223_2145/REPRODUCE.md) · [实验代码](deployment_variants/20261223/gdn_tau40_cross_task_20261223_2145/)

MT-Bench、GSM8K 和 HumanEval 各测 15 种方法。两轮各 2,880 条请求，复测沿用首轮题目和方法顺序。TAU40 相对折外固定深度的复测解码收益为 **9B +5.924%～+7.924%**、**4B +3.271%～+4.244%**。4B 在 HumanEval 上的端到端收益区间跨零。

## 12 月 23 日 · Qwen3.5-9B 与 4B 的 P1 定价对照和 P2 组件复核

[中文报告](results/gdn_p1_p2_20261223_1846_r2/REPORT.md) · [论文表格](results/gdn_p1_p2_20261223_1846_r2/paper.pdf) · [512 条正式记录](results/gdn_p1_p2_20261223_1846_r2/) · [配对收益与置信区间](results/gdn_p1_p2_20261223_1846_r2/tables/effects.csv) · [复算说明](results/gdn_p1_p2_20261223_1846_r2/REPRODUCE.md) · [实验代码](deployment_variants/20261223/gdn_p1_p2_20261223_1846_r2/)

在 32 道已曝光开发题上，统一边际价格 0.4 的 TAU40 相对同算子 M1，9B 和 4B 的综合解码吞吐分别提升 **0.465%** 和 **0.537%**。P2 在统一价格下分别复核动态预测、提前锁定和一步补齐。两阶段各 256 条请求，全部与同卡普通解码逐 token 一致。

## 12 月 23 日 · Qwen3.5-9B 与 4B 的自适应 MTP 组件消融

[中文报告](results/gdn_ablation384_20261223_1607/REPORT.md) · [英文论文表格](results/gdn_ablation384_20261223_1607/paper.pdf) · [384 条逐题结果](results/gdn_ablation384_20261223_1607/receipts_384.csv) · [配对统计](results/gdn_ablation384_20261223_1607/check_effects.csv) · [复算说明](results/gdn_ablation384_20261223_1607/REPRODUCE.md) · [实验代码](deployment_variants/20261223/gdn_ablation384_20261223_1607/)

在同一批 32 道开发题上完成 384 次自然生成，全部与各自同卡的普通解码逐 token 一致。相对保留相同判断路径的静态预测，动态预测使 9B、4B 综合解码吞吐分别提升 **18.577%** 和 **17.230%**。提前锁定和一步补齐均有正收益。硬件定价未超过历史 0.4 阈值，4B 改用专属价格后吞吐下降 1.888%。

## 12 月 23 日 · Qwen3.5-4B 自适应 MTP 全深度复核

[中文报告](results/gdn_4b_512_20261223_1354/REPORT.md) · [论文六表](results/gdn_4b_512_20261223_1354/tables/paper/tables.pdf) · [逐题结果](results/gdn_4b_512_20261223_1354/data/4B/requests.csv) · [复算说明](results/gdn_4b_512_20261223_1354/REPRODUCE.md) · [实验代码](deployment_variants/20261223/gdn_4b_512_20261223_1354/)

在 32 道开发题上补测 512 条，合并历史 224 条后，704 条投机输出均与同卡普通解码逐 token 一致。沿用 9B 价格的 C5-11 对 Fixed-1～15 四折折外基线的综合解码收益为 **+15.879%**（95% 区间 +13.105%～+23.836%），端到端收益为 **+13.545%**。24 条独立复测显示解码速率有 −0.801% 的跨批偏移，8K 下两套定价的差距暂不能判定。

## 12 月 21 日 · Qwen3.5-4B 自适应 MTP 扩大复核

[中文报告](results/gdn_4b_m1_32_20261221_2314/REPORT.md) · [逐题配对](results/gdn_4b_m1_32_20261221_2314/tables/4B/paired.csv) · [4B 与 9B 同题对照](results/gdn_4b_m1_32_20261221_2314/tables/scale_comparison.csv) · [CPU 复算](results/gdn_4b_m1_32_20261221_2314/REPRODUCE.md) · [实验代码](deployment_variants/20261221/gdn_4b_m1_32_20261221_2314/)

在 32 道开发题、224 条自然生成请求中，沿用 9B 参数的 C5-11 相对 SVIP 的综合解码吞吐提升 **5.709%**（95% 区间为 4.612%～7.067%），相对四档折外固定深度提升 **15.387%**。192 条投机输出均与同卡普通解码逐 token 一致。4B 的固定深度比较仅覆盖各组预设的四档。

## 12 月 21 日 · Qwen3.5-4B 自适应 MTP 迁移

[中文报告](results/gdn_4b_transfer_20261221_2040/REPORT.md) · [双卡吞吐](results/gdn_4b_transfer_20261221_2040/T5_adaptive.csv) · [逐题配对](results/gdn_4b_transfer_20261221_2040/T7_paired.csv) · [代码与复算](deployment_variants/20261221/gdn_4b_transfer_20261221_2040/)

双 RTX 4090 共完成 192 次自然生成，168 次投机输出与同卡普通解码逐 token 一致。8 道换题复核中，相对初筛冻结的分组最佳固定深度，直接迁移 9B 的 C5-11 提升 **6.735%**，按 4B 成本重新定价后提升 **5.303%**。两项均为开发集综合解码吞吐增益。

## 12 月 21 日 · Ling-3.0-tiny 原生 MTP 训练与评估

| 实验 | 公开数据与覆盖范围 |
|---|---|
| [R8 选深快测与换题复核](results/kda_r8_quick_qs446_first/REPORT.md) | [44 组初筛](results/kda_r8_quick_qs446_first/screen/SPEED.md)共 352 次请求，[换题复核](results/kda_r8_quick_qs446_first/confirm/summary.md)共 48 次。相对原生固定 3 枚，S1a100 的综合解码收益从 +1.878% 变为 −0.002%，D 从 +1.531% 变为 −0.194%。[代码与复算](deployment_variants/20261221/kda_r8_quick_qs446_first/) |
| [R8 全深度决策 P4.3–P4.4](deployment_variants/20261221/kda_r8_p43_p44_20261221_1515/) | 本次发布九组实验代码与[判断费用诊断](deployment_variants/20261221/kda_r8_diagnostics_20261221_1715/)，不含本轮结果。 |
| [R8 自适应选深 P4.1–P4.2](results/kda_r8_p41_p42_20261221_0949/REPORT.md) | 246 个同前缀起点，864 次自然生成。自适应 C3 相对原生固定 3 枚的解码吞吐在主卡下降 1.345%，在复核卡下降 1.131%。[配对区间](results/kda_r8_p41_p42_20261221_0949/T8.csv) · [代码与复算](deployment_variants/20261221/README.md) |
| [递归训练消融](results/kda_fastmtp_ablation_20261220_1848/REPORT.md) | 34 次训练，738 条同前缀记录，1,440 条自然生成计时。[四折结果](results/kda_fastmtp_ablation_20261220_1848/crossfit.csv) |
| [四步递归训练](results/kda_fastmtp_20261220_1633/REPORT.md) | 738 条同前缀记录，960 条自然生成计时，492 个离线回放起点。[速度表](results/kda_fastmtp_20261220_1633/speed_summary.csv) |
| [四种草稿头](results/kda_draft_quality_20261220_1429/README.md) | 984 条候选链与分层配对区间 |
| [七方法对照](results/kda_mtp_baselines_20261220_1117/README.md) | 已暂停，1,243 条封存记录，168 组完整配对 |
| [P3.3a 第三枚追加](results/kda_mtp_p33a_overnight_20261219_2258/README.md) | 124 个起点的离线决策复核，缺完整 GPU 记录 |

[训练、评测代码和 CPU 复算](deployment_variants/20261220/README.md)
<!-- end-ling-20261220 -->

[12 月 19 日 Ling-3.0-tiny 首枚早停与第三枚追加的 2×2 消融（KDA P3.2d）](results/kda_mtp_p32d_joint_20261219_2045/README.md) · [中文报告](results/kda_mtp_p32d_joint_20261219_2045/REPORT.md) · [五张实验表](results/kda_mtp_p32d_joint_20261219_2045/TABLES.md) · [同前缀回放](results/kda_mtp_p32d_joint_20261219_2045/T1_replay.csv) · [32K 自然生成](results/kda_mtp_p32d_joint_20261219_2045/T2_32K.csv) · [配对区间](results/kda_mtp_p32d_joint_20261219_2045/T5_32K.csv) · [代码与复算](deployment_variants/20261219/kda_mtp_p32d_joint_20261219_2045/README.md)

[12 月 19 日 Ling-3.0-tiny 自适应 MTP 执行优化与闭环验证（KDA P3.2b–P3.2c）](results/kda_mtp_p32b_execution_20261219_1836/README.md) · [中文报告](results/kda_mtp_p32b_execution_20261219_1836/REPORT.md) · [九张实验表](results/kda_mtp_p32b_execution_20261219_1836/TABLES.md) · [同前缀复测](results/kda_mtp_p32b_execution_20261219_1836/T7_replay.csv) · [32K 自然生成](results/kda_mtp_p32b_execution_20261219_1836/T8_online.csv) · [历史反馈复核](results/kda_mtp_p32b_execution_20261219_1836/history_feedback.csv) · [代码与复算](deployment_variants/20261219/kda_mtp_p32b_execution_20261219_1836/README.md)

[12 月 19 日 Ling-3.0-tiny 短链自适应 MTP（KDA P3.2a）](results/kda_mtp_p32a_short_chain_20261219_1743/README.md) · [中文报告](results/kda_mtp_p32a_short_chain_20261219_1743/REPORT.md) · [九张实验表](results/kda_mtp_p32a_short_chain_20261219_1743/TABLES.md) · [同前缀配对吞吐](results/kda_mtp_p32a_short_chain_20261219_1743/T7_pairs.csv) · [控制器实测开销](results/kda_mtp_p32a_short_chain_20261219_1743/T8_overhead.csv) · [代码与复算](deployment_variants/20261219/kda_mtp_p32a_short_chain_20261219_1743/README.md)

[12 月 19 日 Ling-3.0-tiny 自适应 MTP（KDA P3.0–P3.1）](results/kda_mtp_p3_adaptive_pilot_20261219_1424/README.md) · [中文报告](results/kda_mtp_p3_adaptive_pilot_20261219_1424/REPORT.md) · [解码吞吐](results/kda_mtp_p3_adaptive_pilot_20261219_1424/T1_throughput.csv) · [配对区间](results/kda_mtp_p3_adaptive_pilot_20261219_1424/T6_pairs.csv) · [384 条逐请求记录](results/kda_mtp_p3_adaptive_pilot_20261219_1424/requests.csv) · [代码与复算](deployment_variants/20261219/kda_mtp_p3_adaptive_pilot_20261219_1424/README.md)

[12 月 19 日 Qwen3.5-9B 自适应 MTP 跨熵对照（GDN P1）](results/gdn_mtp_p1_20261218_1557/README.md) · [中文报告](results/gdn_mtp_p1_20261218_1557/REPORT.md) · [七张实验表](results/gdn_mtp_p1_20261218_1557/tables/TABLES.md) · [7,168 条逐请求记录](results/gdn_mtp_p1_20261218_1557/tables/cases.csv) · [复算方法](results/gdn_mtp_p1_20261218_1557/tools/README.md)

[12 月 19 日 Ling-3.0-tiny 草稿延伸与深度复验（P2.6–P2.7）](results/kda_mtp_p26_p27_20261219_1012/README.md) · [完整报告](results/kda_mtp_p26_p27_20261219_1012/REPORT.md) · [固定深度](results/kda_mtp_p26_p27_20261219_1012/T4_natural.csv) · [同前缀上限](results/kda_mtp_p26_p27_20261219_1012/T6_bounds.csv) · [代码与复算](deployment_variants/20261219/kda_mtp_p26_p27_20261219_1012/README.md)

[12 月 19 日 Ling-3.0-tiny KDA 原生 MTP 深度实验（P2.1–P2.5）](results/kda_mtp_p2_20261218_2126/SUMMARY.md) · [完整报告](results/kda_mtp_p2_20261218_2126/REPORT.md) · [固定深度](results/kda_mtp_p2_20261218_2126/T3.csv) · [同前缀上限](results/kda_mtp_p2_20261218_2126/T5.csv) · [代码与复算](deployment_variants/20261218/kda_mtp_p2_20261218_2126/README.md)

[12 月 18 日 Qwen3.5-9B 自适应 MTP 数值一致性复验（P0）](results/gdn_mtp_p0_20261218_1055/REPORT.md) · [512 条逐题记录](results/gdn_mtp_p0_20261218_1055/panel_pairs.csv) · [算子消融](results/gdn_mtp_p0_20261218_1055/diagnostics.md) · [代码与复算](deployment_variants/20261218/gdn_mtp_p0_20261218_1055/README.md)

[12 月 18 日 Qwen3.5-9B 自适应 MTP 组件选型](results/gdn_mtp_component_selection_20261217_2025/REPORT.md) · [C9-11 重复率与数值分叉审计](results/gdn_mtp_component_selection_20261217_2025/repetition_audit/AUDIT.md) · [逐题配对与复算](results/gdn_mtp_component_selection_20261217_2025/README.md) · [实验代码](deployment_variants/20261217/gdn_mtp_component_selection_20261217_2025/README.md)

[12 月 17 日 Utility-v3 与 SVIP 决策对照](results/gdn_mtp_v3_decision_audit_20261217_1031/REPORT.md) · [逐题配对](results/gdn_mtp_v3_decision_audit_20261217_1031/prompt_pairs.csv) · [脱敏数据复算](results/gdn_mtp_v3_decision_audit_20261217_1031/REPRODUCE.md) · [实验代码](deployment_variants/20261217/gdn_mtp_v3_decision_audit_20261217_1031/README.md)

[12 月 17 日 Utility-v3 多轨迹试点](results/gdn_mtp_v3_multiref_20261216_2140/README.md) · [中文报告](results/gdn_mtp_v3_multiref_20261216_2140/REPORT.md) · [逐请求与配对复算](deployment_variants/20261216/gdn_mtp_v3_multiref_20261216_2140/README.md)

[Utility-v3 组件消融报告](results/gdn_mtp_v3_component_ablation_20261216/REPORT.md) · [结果与逐前缀复算](results/gdn_mtp_v3_component_ablation_20261216/README.md) · [代码](deployment_variants/20261216/gdn_mtp_v3_component_ablation/README.md)

12 月 16 日，使用已有 GPU 计时在 CPU 上回放 2,852 个前缀。单预测器逐枚检查相对冻结 V3 的回放吞吐在 8K 变化 +0.748%，在 32K 变化 −0.010%。独立 GPU 确认待完成。

[12 月 16 日 MTP 实验源码与复现入口](deployment_variants/20261216/README.md)收录 Oracle 与 LOCK 消融、Stop-Value 和目标及草稿隐藏状态探测。

[Utility-v3 三轮最终结果](results/gdn_mtp_utility_v3/final_20261216/README.md) · [V3 代码与复算](deployment_variants/20261216/gdn_mtp_utility_v3/final/README.md) · [Utility-v4 正式确认](results/gdn_mtp_target_feedback_v4/README.md) · [复算与代码](deployment_variants/20261215/README.md)

12 月 16 日，Utility-v3 完成 8,064 条正式请求。8K、32K 各 96 题，每题重复三次。V3 解码吞吐分别为 142.787 和 140.366 tok/s，相对使用同一预测器的强制间隔 1 分别变化 −0.219% 和 +3.579%，两档的 95% 置信区间均跨零。

在 Qwen3.5-9B 的 V4 确认题上，历史分歧反馈相对同题 V3 的解码吞吐变化为 8K +0.594%、32K −3.029%，两档区间均跨零。

[12 月 15 日自适应 MTP 完整结果](results/gdn_mtp_cost_aware_extended/final_20261215/README.md)收录原版 5,376 条及双卡新题集 9,408 条请求。Utility-v2 上限从 7 提到 15 时，8K 和 32K 的吞吐分别提高 1.899% 和 0.297%，两档的 95% 区间均包含零。

[12 月 14 日自适应 MTP 实验](results/gdn_mtp_cost_aware_extended/README.md)收录 4,544 条线上请求、深度 1–15 扫描、交叉回放和复算代码。

[12 月 13 日实验更新](results/release-20261213.md)收录 4090 长解码、MTP 深度与决策时机、State Reader 和 GDN FP32 LiveCodeBench 结果。

[已运行实验与可复算结果](results/README.md)涵盖 KDA 256K、GDN W16、双 RTX 4090 长解码吞吐和 128K RULER。

[PRO 6000 上的 KDA TileLang 批量直接读出](results/kda_pro6000_4k_tilelang/README.md)收录 4K 三路配对计时、数值核验和复跑入口。

本目录包含两套现有 checkpoint 的写回实现、校准、留出验证和端点评测。数据输出在服务器同目录的 run 下。各命令均从本目录执行，使用实验服务器已有运行环境。每个阶段可以单独执行。

[近期实验与代码](results/release-20261208.md)收录 PRO 6000 的 4K／8K 六组实测、GDN 同前缀诊断，以及表一冻结配置和 GPQA／LiveCodeBench 的阶段性结果。
[最新结果](results/README.md)收录 ReplaySSM 的三张实验表、AIME26 三 seed 记录和 GPQA／LiveCodeBench 的普通解码快照。

## 当前实验面板

| 模型 | 固定 Hadamard 与全 INT8 对照 | 正式面板 | 每条作答的长度预算 |
|---|---|---|---|
| Qwen3.5-9B / GDN | 沿 K 旋转，C128 按 V 列存 scale | 8 个配置 × 30 道题 × 2 个 seed，共 480 条 | 最多生成 81,920 个 token |
| Ling-3.0-tiny / KDA | 沿 V 旋转，R128 按 K 行存 scale | 9 个配置 × 30 道题 × 2 个 seed，共 540 条 | 180,224 减去 prompt 长度，再预留 512 个 token |

两组都用生成种子 1 和 2。表中数量是实验设计。KDA 的 176K 面板先运行第 11–30 题的 seed 1，扩展面板沿用这 180 条的位置，再为其余 360 条分配任务。正式配置名与两个模型的预算见 [面板配置](config/panel.json)。实现入口为 [初始协议](endpoint_protocol.py) 和 [KDA 扩展面板](kda_canonical60/prepare.py)。

## 从代码仓库开始

有 Python 3 和 PyTorch 的机器可以直接运行以下检查。它们在 CPU 上核对紧凑状态、舍入和字节数，无需模型权重。

```bash
python check.py gdn --device cpu
python check.py kda --device cpu
```

完整模型回放与正式生成使用 Linux、CUDA 和项目固定的模型及推理环境。主要依赖包括 Qwen3.5-9B、Ling-3.0-tiny、实验使用的 SGLang v0.5.19 源码树，以及原实验的无答案题单、校准文档、采样器和 CPU 评分器。资产布局见 [study.py](study.py)、[模型清单代码](manifest.py) 和 [协议入口](endpoint_protocol.py)。机器上的权重、校准产物、标准答案和逐题作答保存在实验存储中。

独立运行的源码保留了原实验的 GPU 与输入哈希检查。部署模板使用示例主机名、挂载目录和 GPU UUID。按目标设备填写站点配置后，下面的命令会在新目录生成部署副本。原实验中绑定源码和协议字节的资格记录对应原站点配置。新站点应运行相应的资格检查。

```bash
cp config/site.example.json config/site.local.json
# 填写 config/site.local.json，GPU 字段填 nvidia-smi 显示的 UUID，去掉 GPU- 前缀
python tools/render_site.py config/site.local.json ../gdn-kda-site
```

GDN 的融合解码在 [gdn_fast_state.py](gdn_fast_state.py)，KDA 的融合解码在 [kda_fast_state.py](kda_fast_state.py)。[decode_ab](decode_ab/) 保存单独测试的加速候选。GDN 和 KDA 的 CUDA Graph 各有实现、验证与切换入口。[GDN CUDA Graph](gdn_cuda_graph/README.md) · [KDA CUDA Graph](kda_cuda_graph/README.md)

[代码清单](CODE_INVENTORY.md) 给出了行数和各部分边界。多机运行以本仓库的调度脚本为底本，部署间有差异的版本以补丁保存在 [deployment_variants](deployment_variants/README.md)。

## KDA 的 176K 首批 20 题

Ling 的 9 个配置各做 `aime26_11` 至 `aime26_30`，生成种子均为 1。SGLang 的上下文长度和总 token 预算均为 180224。每题最多生成 `180224 − prompt token 数 − 512` 个 token。YaRN 参数、采样器、冻结名单和融合内核沿用 256K 实验。

```bash
cd /srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128
python3 -Bu kda_176k.py prepare
python3 -Bu kda_176k.py run
```

`run` 等当前 256K 样本正常结束并评分，在请求边界接管 GPU 1。它使用 176K 容量核对原实现与融合内核，并对比两种长度下 9 个配置的短生成 token，然后启动 180 条全新正式作答。续跑使用同一命令。每题的 token、终止原因和分数在 `cohorts/kda_176k/run/kda/endpoints/formal/`。`cohorts/kda_176k/build.json` 记录两版源码、协议和逐题预算，`transfer/` 记录交接。原 256K 样本保存在 `run/kda/endpoints/formal/`。

## 重现

```bash
cd /srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128
python3 -u manifest.py gdn
python3 -u manifest.py kda
bash run.sh gdn check --device cuda
bash run.sh kda check --device cuda
```

各分支从真实模型抓取 FP 参考状态，再决定名单。下面的示例在一张卡上串行运行；另一张卡可独立执行另一个分支。

```bash
kind=gdn   # 也可设为 kda
bash run.sh "$kind" capture
bash run.sh "$kind" fit
python3 endpoint_protocol.py "$kind"
CUDA_VISIBLE_DEVICES='' bash run.sh "$kind" export_masks
bash run.sh "$kind" replay
bash run.sh "$kind" offline
CUDA_VISIBLE_DEVICES='' bash run.sh "$kind" summarize
```

历史答题面板可用下面的命令接续。先执行 12 个输出 token 的短测，再跑同一道题的完整自由生成，随后补齐历史种子。每个正式样本使用原本的输出上限。脚本按配置、题号、种子检查已经完成的记录，遇到重复活跃请求会退出。恢复中断样本会从头生成该样本。两套模型各用一张卡。

```bash
bash gdn_sglang_panel.sh
bash historical_panel.sh kda
```

单独选择一组配置或分批恢复时，已有面板驱动应先结束，避免在同一张卡重复占用显存。

```bash
flock -n run/gdn.gpu.lock bash gdn_sglang.sh formal \
  --questions 1 2 --seeds 1 2 --methods H8 H_col_16 H_row_c_16
flock -n run/kda.gpu.lock bash run.sh kda generate --mode formal \
  --questions 11 12 --seeds 1 --methods H8 H_row_r_16 DAMP16 H_G32_16
CUDA_VISIBLE_DEVICES='' bash run.sh gdn score --sglang
CUDA_VISIBLE_DEVICES='' bash run.sh kda score
flock -n run/gdn.gpu.lock bash gdn_sglang.sh readouts
bash run.sh kda paired_readouts
CUDA_VISIBLE_DEVICES='' /srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python gdn_sglang_summary.py
CUDA_VISIBLE_DEVICES='' bash run.sh kda summarize
```

指定额外生成种子时使用同一个 --seeds 列表执行所有待比配置。不同种子是同一题上的重复采样。Qwen 的历史 Canonical60 是第 1–30 题、种子 1 和 2；Ling 的历史 256K 面板是第 11–30 题、种子 1。默认仅排入这些已核实的种子。抽随机保护名单另有三个固定种子 11939、23143、38713。

## Qwen 正式生成的 SGLang 后端

GDN 的新作答使用物理 GPU 0、SGLang 0.5.19 和单请求解码。原生 Triton chunk prefill 在整段 prompt 末产生 FP32 状态。程序在这唯一一次状态提交时转换基底并写入物理分区。随后每个 token 的融合 Triton 内核直接读上一步的 FP16、INT8 和 FP32 scale，计算原递推和当步读出，再重算 scale 并写回。K-H 在同一内核内对归一化 q/k 做七级快速 Walsh–Hadamard 变换。DAMP 使用原冻结的逐 head SR 排列与缩放。FP 对照走 SGLang 原生 FP32 recurrent 内核。启动分配的稠密状态池在第一条实验请求之前释放；每个 FP32 对照请求按需保留自己的全精度状态。

端点由原 Qwen 采样器读取 SGLang 的原始 logits。题面、冻结名单、每题最多 81,920 个输出 token、终止 ID 和 FrozenV4 评分与原协议一致。跨后端的浮点结果可以有差异。SGLang 全套成绩在 run/gdn_sglang 下独立配对。run/gdn 中的 Transformers 先导作答、校准与既有留出实验仍分别标注其运行后端。

速度表中的 persistent_one_layer 统计跨 token 的数值状态。当前单请求 SGLang 实现还在请求内创建固定索引。保护 16 个方向时，每层 high/low 索引和方向映射合计有 49,152 个逻辑字节。CUDA 实测这三个张量占用的底层存储合计为 77,824 字节，因为 low_indices 仍引用 nonzero 结果的两列。H8 每层索引实存 81,920 字节，DAMP16 加上 SR 缩放、排列和逆排列后每层 159,744 字节。全请求另有一个 8 字节的状态槽号。归一化 H128 的 FP32 矩阵占 65,536 字节，按模型共享。逐层实测值见 run/gdn_sglang/qualification/index_storage.json。

下列命令适用于独占本实验 GDN 工作槽时单独复查。整组接续入口 gdn_sglang_panel.sh 会自行加锁，逐题逐 seed 继续。

```bash
flock -n run/gdn.gpu.lock bash gdn_sglang.sh fixture
flock -n run/gdn.gpu.lock bash gdn_sglang.sh hf-bench
flock -n run/gdn.gpu.lock bash gdn_sglang.sh qualify
```

run/gdn_sglang/qualification 内的 kernel_cuda.json 保存参考量化的逐字节比较，actual_layer_checks.json 保存真实模型的逐层误差，hf_speed.json 与 sglang_speed.json 保存相同固定 token 的实测速度。正式逐题生成、终止和独立 CPU 评分位于 run/gdn_sglang/endpoints/formal。

## 校准与留出回放的真实运算

- Qwen3.5-9B 使用原 Transformers 的 chunk prefill 和 recurrent decode。逻辑 state 为 [1,32,128,128]，24 层。K-H 同时变换 state、归一化后的 q 和 k。当前配置在一段 prompt 末态执行一次写回，随后每次 decode 执行一次。V 列布局先收集 112 个剩余列，各沿 128 个 K 做 absmax；K 行布局先剔除所保护的行，每个 V 列只在 112 个剩余 K 中取 absmax。FP32 scale 的数值下界沿用原源码，INT8 使用就近舍入、半整数舍入到偶数、裁剪到 [-127,127]。
- Ling-3.0-tiny 有 18 个 KDA 层，每层 16 个 head。HF 留出回放在原 FLA chunk 和 recurrent 操作处接入，逻辑 state 为 [1,16,128,128]。同一张 V 变换作用于各行，原 K 衰减门逐行保留。内核收到旋转后的 v，输出前按原坐标做逆变换。prefill 内核产出的末态已在旋转基底，只进行一次压缩写回。正式端点评测复用原 SGLang 256K、BF16、单请求、PyTorch 确定性采样运行器。其物理缓存先把 [H,V,K] 转成逻辑 [H,K,V] 再分区，读回时做反向转置。
- 两个模型的正交变换均为原 H128 归一化 Sylvester 矩阵，首行与首列全为正，无随机符号。跨 token 保存的数值仅有 FP16 高精度区、剩余 INT8 区和 FP32 scales。掩码索引属于静态模型数据。卷积缓存、普通注意力 KV 及单步解包工作区都与 recurrent state 单独核算。
- 真实模型零保护与全保护分别对比原量化计算与同基底 FP16 写回。真实模型资格文件同时记录浮点旋转前后的逐步状态、输出投影、logits 偏差。固定真实 state 和 query 的坐标恒等另以 FP64 验证。Ling 同进程从同一 FP 状态、普通注意力和卷积缓存分支，对第二次 FP 回放逐元素验证；另保留与冷启动参考的漂移。

## 名单、读出与比较

- 拟合使用 4 篇 WikiText 训练文档，SR 网格验证使用另 2 篇，最终留出使用 3 篇。每篇取相同的 96、160 token 边界，先对文档内等权平均，再对文档等权平均。校准、验证、端点按样本隔离。
- GDN 每个 head 对全部 128 个方向做未来 16 步单次扰动筛选，对前 24 个候选做 16 步反复量化写回；分数含负值。校准基准是实际层 out_proj 的相对平方误差。最终联合名单在冻结驱动以及整个真实模型上分别跑未来 64 步。64 步是联合留出复核窗口。两个不同布局各有三组随机名单，在真实留出上同时评估。端点的随机对照预先选用了第一个 mask 种子。
- KDA 在当前坐标计算每行平方误差，乘以未来 256 步门值平方连乘的累计权重。代码先把原 log-decay 还原成乘性因子。DAMP 采用 V 侧 scaling/reordering、连续 32 个 V 值、FP32 scale、误差与衰减 Top-16。SR 的缩放指数网格为 0、0.25、0.5、0.75、1，按层/head 在两篇验证文档上最小化式（16）；校准文本、位置和 SR 搜索网格属于本项目实现。V-H/G32 和 V-SR/G32 保留相同量化器、写回、选行算法和字节预算，分别重新选择名单。
- 读出误差为每个 token 每层的输出投影差的平方和除以同位置 FP 基准输出的平方和。全模型回放允许上游扰动影响下游。冻结驱动回放固定 q/k/v 和门值，使用相同 FP32 递推和投影公式；另列模拟器相对真实 FP 路径的误差。原始残差平方总量和 Top-16 占比各自保存。
- 两个基底各自拟合。2×2 交互按（有 H 时全 INT8 到混合的误差降幅）减（无 H 时相同降幅）计算。对随机对照报告三组名单的均值与取值范围。以实际存储张量的字节数检验预算，保留 15、16、17 个方向的邻近点。

DAMP 的定义见[论文 v2 第 5.1 节、式（14）至（16）及附录 A](https://arxiv.org/html/2608.27513v2)。

## 文件

每个模型的 run 目录包含以下证据。

| 路径 | 数据 |
|---|---|
| checkpoint_manifest.json、reference/model.json | 权重和模型源身份、实际运行版本 |
| reference/*.pt、reference/*.json | 真实 FP 状态、驱动、投影、文档 ID 与摘要 |
| fit/masks_frozen.json、fit/layer_*.pt | 完整名单、得分、SR、校准划分与冻结记录 |
| analysis/selected_masks.json.gz、analysis/direction_scores.csv.gz | 逐层逐 head 的名单、各方向得分及随机名单 |
| qualification/real_model.json、qualification/*/fp_repeats_*.json | 同更新链的原生与物理写回比较、全精度跨进程漂移 |
| replay/文档/位置/配置.json | 真实模型逐 token、逐层的相对平方误差 |
| fixed/文档/位置/layer_*.json | 固定驱动联合名单读出、原始残差总量、头内行列分布 |
| codec_cuda.json、analysis/persistent_bytes.csv | FP16、INT8、scale、padding、静态索引与单步工作区 |
| endpoint_protocol.json | 无答案的题目、token、长度、采样器标识、历史种子 |
| endpoints/范围/题号/种子/配置/ | 输入标识、完整输出 token、文本、长度、终止、验证与正式评分 |
| question_replay/、analysis/question_readout_and_rescue.csv | 同一道题的 FP 固定续写读出与真实救回/退化的配对 |
| analysis/formal_summary.json | 实际分母、配对和按题聚类汇总 |

## Ling SGLang 的单 kernel 解码

KDA 的量化配置使用 `kda_fast_state.py`。每层每个 head 的 Triton 程序在一次启动中读取紧凑状态，执行 V 变换、逐 K 衰减和递推，恢复读出基底，并更新 FP16 行、INT8 行及 FP32 scale。Hadamard 的正反变换复现 SGLang 确定性模式的 FP32 逐输入通道乘加顺序。prefill 与 FP-state 对照使用原 SGLang 路径。

从本目录在 Ling 的 RTX 4090 上执行。前三项复现第 0 层真实 token 检查与启动数，第四项验证零保护、全保护和舍入边界。

```bash
bash kda_fused.sh layer-capture
bash kda_fused.sh layer-compare
bash kda_fused.sh layer-profile
bash kda_fused.sh fixture
```

`python3 -u kda_handover.py` 协调正式切换。它保留正在写入的样本，待样本结束且 CPU 完成评分后，在同一张卡上依次执行 `qualify`、`smoke` 和 `formal`。整模型计时使用同一套 256K 配置、同一组强制输入 token、交错执行顺序、预热和 CUDA 同步。核对未通过时，它用原实现续跑。已启动的切换通过 `run/kda_fused/handover/` 查看。意外退出后的续跑命令为 `python3 -u kda_handover.py --resume`。

逐 token 核对、分轮计时和短自由生成记录保存在 `run/kda_fused/qualification/`。正式结果沿用 `run/kda/endpoints/formal/`，新增结果的 `runtime.backend_id` 标识融合实现，`handover/continued.json` 保存切换前已验证样本的哈希与后端。

