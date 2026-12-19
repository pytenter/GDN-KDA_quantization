# KDA P3.2b 数据索引

[中文报告](REPORT.md) · [全表](TABLES.md) · [部署与脱敏复算](../../deployment_variants/20261219/kda_mtp_p32b_execution_20261219_1836/README.md) · [运行与异常](RECOVERY.md)

- [实验协议](protocol.json)、[输入清单](inputs.csv)、[同前缀起点](anchors.json)、[模型及模板摘要](assets.json)、[冻结折外参数](short.json)。models.json 是引擎初始化时继承的上轮固定文件，不在本轮拟合。
- [表 1](T1_natural.csv) 的自然固定两枚与 [表 8](T8_online.csv) 的自适应闭环属于不同批次。两者各有 `*_requests.csv` 原始请求时间、输入输出哈希、峰值显存、结束类型和 GPU 运行情况。`*_rounds.jsonl.gz` 对每个请求保存列名及所有轮次，单位为 token。before 是本轮开始前已交付数，k 是实际提议深度，w 是验证宽度，L 是引擎接受数，N 是经 EOS 和上限裁剪后的真实交付，actions 是观察到第几枚、是否继续和最终决策。首包为一枚，未计入解码分子。调用频率使用解码交付量。`*_verified.csv` 含复算计数。`*_groups.csv` 给出逐题、按熵、按折和按重复的统计。
- [表 2](T2_previous.csv) 来自父版本同一起点的实测三次配对。[不同策略做不同动作的起点](previous_mixed.csv) 只说明相关性。[表 3](T3_forced.csv) 来自本轮强制实验。[原始控制组计时](forced_wall.csv) 对应 [分支记录](probe_branches.jsonl.gz)，严格起点中每次计时都在同初态复原后开始。A 和 B 的预测结果在计时内不会读回，A 不预测。B 的核验在计时后取值。C 只读第二枚刚生成的设备标量，D 先读回再强制。E 使用原决策。
- [表 4](T4_timeline.csv)、[逐条事件](timeline.csv) 与 [CUPTI 活动并集](cuda_gaps.csv) 都是单列诊断。`probe_branches.jsonl.gz` 的 line 记录含主机和设备事件相对时刻，单位微秒。显式时间戳和计时器本身有扰动。`cuda_intervals.jsonl.gz` 含按关联 ID 标注的设备事件起点、长度、所属图、类型、是否为读回。CUDA kernel、内存复制和清零的活动区间只计并集。未观测到本进程活动不等于整卡没有其他工作。重型跟踪的空档量级不能用于替换正式墙钟差。
- [表 5](T5_changes.csv)、[表 6](T6_cost.csv)、[表 7](T7_replay.csv) 源自 [优化分支](opt_branches.jsonl.gz)、[逐次计时](replay_wall.csv) 和 [逐前缀结果](replay_prefix.csv)。所有方法均重新测量。墙钟从设定该轮执行方式开始，到接受、提交、草稿延伸及下一轮种子更新结束，GPU 在两端同步。快照恢复、公共起始宽度重置、诊断哈希和核验在计时外。优化组与原组按真实动作对照同批 P1、P2、P3。时延列 ns 为纳秒，us 为微秒，ms 为毫秒。额外开销先按起点取三次平均，再对起点分布报告均值、中位数与 P95。
- [条件判断](decision.json) 用三次总交付和总纳秒直接比较，点估计为正即进入在线验证。[全方法回放配对](replay_pairs.csv)、[回放分组](replay_groups.csv)、[自然请求配对](closed_pairs.csv)、[第三枚事后标签](marginal.csv)、[历史信息分析](history_signal.csv)、[上限](oracle.csv) 均与实际在线计时分开。
- [表 9](T9_correctness.csv)、[逐起点核对](links.csv)、[CPU 复算误差](audit.json)、[服务器独立复算](recheck.json)、[本地复核](independent.json)、[环境索引](sessions.csv)。原始私有记录由服务器直接读取并逐 token 核验，公开包只含数值、计数、哈希与环境版本。`*_smoke.jsonl.gz` 和各分支中的 check、warm、line 均不计入正式时长。`*_environment.json` 含各阶段启动参数及源码哈希。各 `.sha` 指向该时刻在服务器生效的 src 内容，按部署说明的覆盖顺序复原。

## 额外数值复核

[numerical_replay.jsonl.gz](numerical_replay.jsonl.gz) 仅含 EF2 独立复核的逐轮数值与哈希，不参与计时。前缀交集和历史替换见 [history_feedback.csv](history_feedback.csv) 与 [probability_audit.jsonl.gz](probability_audit.jsonl.gz)。重放的 16 道题和在线闭环使用相同原始输入，不能加进独立样本量。
