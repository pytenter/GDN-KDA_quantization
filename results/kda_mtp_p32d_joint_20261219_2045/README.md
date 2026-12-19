# KDA P3.2d 结果与数据字典

[结论](REPORT.md) · [实验表及逐题结果](TABLES.md) · [实现和复跑](../../deployment_variants/20261219/kda_mtp_p32d_joint_20261219_2045/README.md) · [冻结方案](protocol.json)

## 五张表

| 编号 | 内容 | 复算依据 |
|---|---|---|
| [表 1](T1_replay.csv) | 严格同前缀净吞吐与预定执行成本 | [每次计时](replay_measurements.csv)、[配对](replay_pairs.csv)、[分组](replay_groups.csv)、[敏感性](replay_sensitivity.csv) |
| [表 2](T2_32K.csv) | 自然生成解码与整题吞吐 | [请求](32K_requests.csv)、[复算](32K_measurements.csv)、[逐轮记录](32K_rounds.jsonl.gz) |
| [表 3](T3_32K.csv) | 两个组件的 2×2 消融 | [时间分解](32K_time_decomposition.csv)、[交互项](32K_interactions.csv) |
| [表 4](T4_32K.csv) | 深度分布、接受、交付和判断次数 | [逐题共同起点](32K_common_starts.csv)、[第一遍去重观察](32K_common_summary.csv)、[两遍一致性](32K_repeat_check.csv) |
| [表 5](T5_32K.csv) | 同题比较、普通和多重校正区间 | [分组](32K_groups.csv)、[逐题胜负和删一敏感性](32K_sensitivity.csv) |

## 回放

- [原始分支](replay_branches.jsonl.gz) 每行一个唯一起点。`prefix_sha` 是原始输入和已交付前缀 token 的联合哈希。实际候选串、有效状态和 KV 以摘要记录。`kind=check` 在正式计时外。`kind=wall` 是完整单轮实测，`wall_ns` 是纳秒，`rep` 原始编号 0 到 2，分析表编号 1 到 3。`slot` 是轮换后的计时顺序。`strict` 为假的是尾部检查。另列[短测](smoke.jsonl.gz)、[轨迹请求](replay_requests.csv)及[实际动作](replay_behavior.csv)。
- [同起点增量](incremental_raw.csv)、[按判断分组](incremental.csv)、[区间](incremental_ci.csv)。这里的 `proxy` 为 P1 与 OF1 离线拼接的纳秒数。`extra` 为 Joint 总时间减 proxy，`saving` 为 OF1 减 proxy，`lost` 为 OF1 交付数减 Joint 交付数。`actual_first_us` 为全路径净增量，`allowed_us` 按本批次等吞吐条件倒算。`time_interaction` 是 Joint − DF0 − OF1 + P2 的时间差，`controller_interaction` 先逐个减去实际深度对应的同期预定执行再作差。原始时长为纳秒，带 us、ms 后缀的值按相应单位换算。
- [历史复算](prior.json)、[动作连接](prior_actions.csv)、[从 P3.2a 轨迹重算](trajectory_rebuild.csv)。全部与本轮性能分开。

## 自然生成

`32K_rounds.jsonl.gz` 每个请求一行。`columns` 对应 `data` 每一轮的各列。`seq` 是本轮请求顺序，结合题号、方法和重复号定位。`before` 为轮前累计交付，`k` 为实际草稿数，`w` 和 `target_launch` 为实际目标验证位置数。`L` 为接受的草稿数。`N` 为含目标补发并经过停止裁剪的实际交付。`draft`、`fold` 在逐轮记录中指草稿执行和状态提交次数，题单中的 `fold` 才是折外划分编号。

`actions` 依次记录 [已见草稿数, 继续标志, 本次决定后的深度]。`obs` 只记录预测所需的 p1 或 p1、p2。`values` 按实际决策顺序存放对应 GPU 预测概率。`decision_at=O` 表示第二次判断使用延迟等待路径。P2 不做判断。首枚停止时只记录第一枚特征。所有方法每轮仅有一次设备内日志复制，回传在整题计时结束后。抓取状态和逐起点重放放在独立回放检查中。

总吞吐使用总 token 数除以总秒数，纯解码剔除首个非空包。`32K_time_decomposition.csv` 把总时间差写成单轮变化乘对照轮数，再加新增轮数乘候选单轮均值。共同起点诊断只比较两种策略都实际经过的同题同位置，不能外推到所有可能起点。第一遍去重统计不重复计算第二次相同轨迹。

## 核验、环境与归档

[题单](inputs.csv) · [固定起点](anchors.json) · [冻结模型、阈值和折](short.json) · [资产指纹](assets.json) · [会话](sessions.csv) · [回放环境](replay_environment.json) · [自然生成环境](32K_environment.json)

[状态核对](state_audit.csv) · [跨进程对照](lineage.csv) · [回放 CPU 预测](replay_cpu_predictions.csv) · [自然生成 CPU 预测](32K_cpu_predictions.csv) · [回放执行核验](replay_gate.json) · [8K 判定](32K_gate.json) · [私有回放复核](replay_independent.json) · [私有生成复核](32K_independent.json) · [独立统计复核](independent.json)

回放和闭环引擎以及外层程序均以 0 退出，运行器未记录失败请求。`gate.json` 文件中的 `measurements` 专指逐起点单轮计时数。自然生成计时数由 `n` 和请求文件确定。两个阶段均已完成。8K 序列未触发。`models.json` 为旧部署初始化所需的原有参数，仅 `short.json` 的 F0_1 与 F1_2 用于本轮自适应判断。没有重新训练。

`replay.sha` 和 `32K.sha` 校验从服务器收回的脱敏记录。完整归档通过各目录的 SHA256SUMS 查验。原始提示、答案 token、模型、完整引擎日志和运行机路径保留在私有服务器。
