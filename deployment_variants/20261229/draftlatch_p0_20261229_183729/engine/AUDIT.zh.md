# DraftLatch 补测前的仓库核查

核查对象是 [pytenter/GDN-KDA_quantization](https://github.com/pytenter/GDN-KDA_quantization/tree/8cee6eda6b91598b894d2e509201af7c1daf0707) 的 main 快照 `8cee6eda`。以下证据来自已归档的部署脚本、报告和统计表。服务器上未归档的批次无法从仓库判定。P0 编号为本次审稿问题分配，仓库旧编号可能不同。

## P0-1　深投机上限带来了多少增益

- [Snapshot 与 ReplaySSM 对照](https://github.com/pytenter/GDN-KDA_quantization/blob/8cee6eda6b91598b894d2e509201af7c1daf0707/results/gdn_p0_batch_20261227_1020/sh/P0_sh_results/REPORT.md) 已有固定深度 1–15 扫描、开发集选深和完整 TAU40。它回答固定 k 的最优值和后端差异。
- [旧 P0-1](https://github.com/pytenter/GDN-KDA_quantization/blob/8cee6eda6b91598b894d2e509201af7c1daf0707/results/gdn_p01_gpu0_20261225_2247/P01_GPU0_Results/REPORT.md) 比较同一批前缀下的选深分配与跨折打乱。可用于说明何时分配预算很重要。
- [正式主表 depth.csv](https://github.com/pytenter/GDN-KDA_quantization/blob/8cee6eda6b91598b894d2e509201af7c1daf0707/results/gdn_formal_4090_20261225_135850/GDN_Formal_4090_Results/depth.csv) 给出了完整方法的深度分布。已从原表逐行复算以下占比。`python -B design.py` 可离线复核，原值见 `historical_depth.csv`。统计单位为有输出的验证轮，分母为各深度计数之和。

|模型|长度|轮数|平均 k|k ≥ 8|k ≥ 12|k = 15|
|---|---|---:|---:|---:|---:|---:|
|9B|8K|20,991|3.648|7.160%|5.283%|4.026%|
|9B|32K|19,293|4.458|14.700%|10.667%|6.474%|
|4B|8K|19,035|4.258|13.706%|10.039%|6.525%|
|4B|32K|20,728|4.718|18.043%|12.741%|7.994%|

这些比例证明完整方法会选择较深的草稿。缩短某一轮会改变后续轮次的起点和总轮数，因此不能把直方图截断后推算吞吐。缺口是冻结同一个 DAP 和 OLS，只改变在线上限 K。补跑 K = 4、5、8、12、15 和同批开发集选定的 Fixed。

## P0-2　多输出预测是否必要

- [FixedTarget5](https://github.com/pytenter/GDN-KDA_quantization/blob/8cee6eda6b91598b894d2e509201af7c1daf0707/results/draftlatch_dap_fixed5_20261229_1521/DAP_FixedTarget5_Results/REPORT.zh.md) 在 22,651 个有效开发前缀上跟踪固定事件 L₁₅ ≥ 5，随着观测增长评估 AUROC 和 Brier。使用原 15 维输出经累计最小值校正后的第 5 列。单独训练随 m 改变标签的单输出头是另一个实验。
- [P1 预测与开销复核](https://github.com/pytenter/GDN-KDA_quantization/blob/8cee6eda6b91598b894d2e509201af7c1daf0707/results/gdn_tau40_pred_cost_20261225_091236/P1_review.zh.md) 中 F0-CF 与 F1b-CF 改变输入特征。此前的 STATIC、打乱、NOLOCK 也都无法单独回答输出维度的价值。
- 论文式 (7) 依赖校正后的概率单调性。保留全输出但只读校正后第 m+2 列可检验等价式。直接提取未经校正的一列会同时去除单调性约束，需要单列、全列读原值、全列去校正后再最大化效用三种控制。

补测会使用原冻结权重做精确切片，另用同一批 9B 开发题重新拟合一对对照。独立线性 BCE 没有跨输出的共享隐层，若优化收敛，两种重训模型在对应原始列上应当一致。不能将重训对的差值解释为多任务学习产生的表征增益。

## P0-3　末次判断节省的时间来自哪里

- [P1 时间分解原表](https://github.com/pytenter/GDN-KDA_quantization/blob/8cee6eda6b91598b894d2e509201af7c1daf0707/results/gdn_tau40_pred_cost_20261225_091236/TAU40_P1_Results/cost.csv) 已做 k = 3、5、8、12 的 READ 与 LOCK 配对。16 格平均增量为每次验证 1.618–1.774 ms，另有等待、前向和整轮差。该区间是各格点估计范围。
- [早期组件选择](https://github.com/pytenter/GDN-KDA_quantization/blob/8cee6eda6b91598b894d2e509201af7c1daf0707/results/gdn_mtp_component_selection_20261217_2025/REPORT.md) 有早期策略及设备计算探针。[后端对照](https://github.com/pytenter/GDN-KDA_quantization/blob/8cee6eda6b91598b894d2e509201af7c1daf0707/results/gdn_p0_batch_20261227_1020/sh/P0_sh_results/REPORT.md) 的事件计时覆盖草稿、验证与递推等阶段。未在当前 TAU40 的同一组末次判断上找到完整的四路径增量、单独 GPU 时间和合图对照。

保留旧结果作为历史参照。本批在相同候选链上插入 FEAT 与 DEVICE 两个中间路径，重新测两端以避免跨批相减。独立插桩复测提取、预测与主机读回。在自然解码下额外比较一次图回放的 OLS 与 NoOLS，明确保留主机读回。

## 数据和代码来源

- [原双卡正式部署](https://github.com/pytenter/GDN-KDA_quantization/blob/8cee6eda6b91598b894d2e509201af7c1daf0707/deployment_variants/20261225/gdn_formal_4090_20261225_135850/GDN_Formal_4090/README.md) 提供冻结 SPEED 题单、同卡 AR、吞吐定义及硬件口径。包内 `data/speed.csv`、`data/dev.csv`、`data/partition.json` 为公开元数据。`data/depth.csv` 和 `data/cost.csv` 是历史描述统计。它们不进入本次计时汇总。
- [原始 P1/P2 固定环境](https://github.com/pytenter/GDN-KDA_quantization/blob/8cee6eda6b91598b894d2e509201af7c1daf0707/results/gdn_p1_p2_20261223_1846_r2/REPORT.md) 提供控制器和部署来源。运行时核查私有 r2 原文件，按签名对独立副本应用差异。旧文件、私有题面和模型权重都不随包分发。
- 此包聚焦 9B/4B 的 SPEED-Bench 长上下文机制。其他基准、固定深度或价格扫描、量化、稀疏草稿和跨框架测量均不在本批内。需要扩大论断范围时应另外取证。
