# Ling-3.0-tiny · KDA P3.2a 短链自适应投机解码

[中文研究报告](REPORT.md) · [九张表](TABLES.md) · [代码与复算](../../deployment_variants/20261219/kda_mtp_p32a_short_chain_20261219_1743/README.md) · [原定协议](protocol.json)

## 读表顺序

1. [表 1](T1_labels_oracle.csv) 统计同一轨迹的接受分布和不同可选深度下的事后上限。[表 2](T2_cost.csv) 对比相同执行路径的三个深度，保留原生 Fixed-2。
2. [表 3](T3_q2.csv) 给出第一枚出现后预测连续接受两枚的结果。[表 4](T4_q3.csv) 给出预测连续接受三枚的结果，以及仅凭首枚信息做同一预测的对照。
3. [表 5](T5_stops.csv) 统计首枚后提前停。[表 6](T6_add.csv) 统计第二枚后追加。[表 7](T7_pairs.csv) 以同一起点的交付与耗时之和计算吞吐。[表 8](T8_overhead.csv) 比较真实控制器与相同动作的预定回放。[表 9](T9_gaps.csv) 拆开选择与开销造成的收益损失。
4. 所有百分比变化均以列名指定的基线为分母。主参照为 **同分段图 Fixed-2**。P1、P2、P3 在结果表里表示三个分段固定深度。DF2 表示首枚后以 F2 选择一枚或两枚，EF2 表示第二枚后以 F2 选择两枚或三枚。H、M、G 分别在 F2 上只添加熵、概率间隔、logit 间隔。

## 数据索引

| 文件 | 用途 |
|---|---|
| [inputs.csv](inputs.csv)、[assets.json](assets.json)、[anchors.json](anchors.json) | 题号、原折、输入长度和哈希、模型与 MTP 清单、抽样位置 |
| [scan_requests.csv](scan_requests.csv)、[branch_requests.csv](branch_requests.csv) | 两次抵达相同起点的固定三枚轨迹，逐请求摘要与结束原因 |
| [trajectory.jsonl.gz](trajectory.jsonl.gz) | 逐轮可见特征、有效历史长度、接收与交付、末轮掩码。pos 表示决策时已交付输出数，ctx 是本轮验证前缓存中的逻辑位置数。prefix_sha 同时绑定题面及完整已交付输出 |
| [scan_branches.jsonl.gz](scan_branches.jsonl.gz)、[branch_branches.jsonl.gz](branch_branches.jsonl.gz) | 固定深度探针及三次计时，逐起点控制器与预定动作的配对原始收据。check、profile、qualification、validation 不进入吞吐 |
| [ordered_wall.csv](ordered_wall.csv)、[stage_profiles.csv](stage_profiles.csv)、[anchors_measured.csv](anchors_measured.csv) | 每次固定深度墙钟、独立 GPU 分段和切图耗时、起点纳入状态。arm=0 代表原生 Fixed-2 |
| [live_preset.csv](live_preset.csv)、[paired_support.csv](paired_support.csv)、[choices.csv](choices.csv) | 三次配对原始墙钟、同次采集的绝对吞吐、选择和交付。paired_support 是单轮复位回放，不是自然请求吞吐 |
| [models.json](models.json)、[short.json](short.json)、[training_costs.csv](training_costs.csv)、[probabilities.jsonl.gz](probabilities.jsonl.gz) | 旧控制器系数、新的逻辑回归系数和训练折、每折成本与阈值、折外概率。均不含语言模型权重 |
| [increments.csv](increments.csv)、[calibration.csv](calibration.csv)、[fold_counts.csv](fold_counts.csv) | 特征增量、概率分箱、每个实验的训练与测试轮数 |
| [within_prompt.csv](within_prompt.csv)、[prompt_auc.csv](prompt_auc.csv)、[price_calibration.csv](price_calibration.csv) | 题内辨别力及决策阈值附近的校准。near 为阈值 ±0.05，和上下两组重叠 |
| [labels.csv](labels.csv)、[full_stops.csv](full_stops.csv)、[full_add.csv](full_add.csv)、[L1_discrimination.csv](L1_discrimination.csv) | 整条轨迹的标签、首停、追加、首枚成功后条件分析。终止轮单列 |
| [early_vs_late.csv](early_vs_late.csv)、[streak.csv](streak.csv)、[streak_policy.csv](streak_policy.csv) | 提前锁定和第二次判断的折外差异、过去八轮都通过两枚的条件统计。proxy 为按训练折门槛折算的等价 token，不能当实测吞吐 |
| [oracle.csv](oracle.csv)、[oracle_decisions.csv](oracle_decisions.csv)、[history.json](history.json) | 本轮事后上限、逐起点选择和 P2.7 与 P3.1 复算。两批前缀不混合 |
| [combination_gate.json](combination_gate.json)、[fold_net.csv](fold_net.csv)、[by_prompt.csv](by_prompt.csv)、[price_comparison.csv](price_comparison.csv)、[policy_contrasts.csv](policy_contrasts.csv) | 组合准入判据、按折与按题汇总、旧新成本、成对的零开销及净变化 |
| [verification.json](verification.json)、[audit.json](audit.json)、[scan_environment.json](scan_environment.json)、[branch_environment.json](branch_environment.json) | 私有主机检查和脱敏独立复算、加载模块哈希、Graph 与状态规格 |
| [retry_audit.csv](retry_audit.csv)、[复测说明](RECOVERY.md)、[SHA256SUMS](SHA256SUMS) | 首次配对采集失败原因、修复和校验和 |

归档只含脱敏数值记录。私有输入、输出 token 序列和完整服务日志保留在原机器。未新增自然闭环部署结果。
