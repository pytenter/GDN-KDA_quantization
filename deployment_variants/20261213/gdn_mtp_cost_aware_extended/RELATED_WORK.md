# 成本感知 MTP 与已有工作的关系

检索更新至 2026 年 12 月 13 日。以原文的推理动作区分方法。单独讨论候选生成、送验长度、额外观察和跨请求调度。检索覆盖 adaptive speculative decoding、optimal stopping、lookahead、value of information、hardware-aware draft length、dynamic programming、semi-Markov、verification scheduling、observation interval、acceptance prediction 和 learned continuation value。重点查看原文算法、公式及可核对的实现。检索结果不能证明没有更早的近似方法。

## 核心对照

“当前”指读取本轮已生成的草稿信号。“生存”指直接建模或推出连续接受到第 j 枚的概率。“检查”指在策略中单独给再判断一次计价。“间隔”指轮内可以决定离下一次观察还生成几枚。“锁定”指提前决定继续生成到某个较长深度且其间无需检查。表中“未见”限于所列章节。“实测”指原论文报告了真实设备上的推理比较，不代表复现过其系统。

| 方法与定位 | 当前 | 生存 | 硬件成本 | 检查 | 间隔 | 锁定 | 学习继续价值 | 有限时域动态规划 | GPU 端到端 |
|---|---|---|---|---|---|---|---|---|---|
| [Hibana](https://arxiv.org/html/2611.10469#S3.SS3.SSS1) 自回归分支，§3.3.1 式 2 | 轮前历史 | 几何近似 | 深度斜率 | 未见 | 轮前一次 | 是 | 未见 | 枚举长度 | 实测 |
| [SVIP](https://arxiv.org/html/2411.18462v2#S2.SS2) §2.2 算法 1 | 是 | 熵界 | 未见 | 未见 | 逐枚 | 否 | 未见 | 阈值 | GPU 型号待核 |
| [DLoop](https://arxiv.org/html/2610.07659v2#S3.SS2) §3.2–3.3 | 是 | 块内对数概率 | 门控阈值 | 未见 | 固定块 | 块内固定 | 未见 | 阈值 | 实测 |
| [PACER](https://arxiv.org/html/2602.01274#S3.SS2) §3.2 | 是 | 逐枚估计取块均值 | 未见 | 未见 | 固定块 | 块内固定 | 未见 | 递增阈值 | 实测 |
| [AdaEAGLE](https://arxiv.org/html/2412.18910#S3) §3.1–3.3 | 轮前，混合版加阈值 | 直接预测长度 | 非对称损失 | 未见 | 轮前一次 | 是 | 未见 | 长度预测 | 实测 |
| [ForeSpark](https://arxiv.org/html/2611.13442#S5) §5.2–5.4 | 草拟前后 | 是 | Graph 桶延迟 | 未见 | 两阶段 | 轮前分配 | 未见 | 联合预算搜索 | 实测 |
| [HybridSpec](https://arxiv.org/html/2611.04055#S3) §3.1–3.3 | 是 | 长度收益 | 分段成本与路由 | 未见独立项 | 固定纠正时点 | 选送验长度 | 未见 | 局部修正 | 实测 |
| [HeteroSpec](https://aclanthology.org/2026.acl-long.589.pdf) §4.1–4.3 | 是 | 路径熵分层 | 部署校准 | 未见 | 树扩展调节 | 树预算 | CART 估复杂度 | 未见 | 实测 |
| [SpecDec++](https://arxiv.org/html/2405.19715#S4) §4.2、训练目标与算法 | 是 | 累积拒绝概率 | MDP 成本推导 | 未见独立项 | 逐枚 | 否 | 拒绝预测 | MDP 理论，推理用阈值 | 实测 |
| [AdaEDL](https://arxiv.org/html/2410.18351#S3) §3 算法 1 | 是 | 熵下界 | 阈值反馈 | 未见 | 逐枚 | 否 | 未见 | 阈值 | 实测 |
| [CORE-DRAFT](https://arxiv.org/html/2612.06332#S4) §4.1–4.3 式 4–7、算法 1 | 是 | 条件概率连乘 | 拟合批量开销 | 未见独立项 | 批内一次路由 | 已有块选长度 | 未见 | 分式规划 | 实测 |
| [Transformers 动态推测](https://huggingface.co/blog/dynamic_speculation_lookahead) Dynamic speculation | 是 | 当前置信度 | 未见 | 未见 | 逐枚 | 否 | 未见 | 阈值 | 实测 |
| 本项目 Utility-v1 | 是 | 直接拟合后累积最小值 | 同前缀实测 | 有 | 1–4 枚 | 是 | Ridge | 近似逆向归纳 | 见本次独立收据 |

## 最接近的部分

- **成本与概率的组合已有直接先例。** [CORE-DRAFT](https://arxiv.org/html/2612.06332#S4.SS2) 对前序已接受的样本做逐位置 logistic 拟合，以连乘给出生存曲线，结合设备成本做 Dinkelbach 路由。它的草稿特征可覆盖最大候选块。这里的第 m 枚检查只能利用前 m 枚。拟合全部后续位置的累计概率、限制可观察信息以及提前决定是否值得再观测，是需要分别做消融的差异。不能将分式规划或收益减时间罚项单独申报为新方法。
- **最优停止也已有直接先例。** [SpecDec++](https://arxiv.org/html/2405.19715#S4.SS2) 将草拟与送验写成 MDP，实际策略以预测拒绝风险触发停止。需区分理论价值函数、估计候选正确概率以及学习“再生成 b 枚后重新判断”的收益。SVIP 和 AdaEDL 只需廉价的局部统计，都是强竞争者。
- **决策频率需要单列对照。** [DLoop](https://arxiv.org/html/2610.07659v2#S3.SS2) 以一块的对数概率和门控下一块，[作者推理入口](https://github.com/naver-ai/DLoop/blob/775dedd71aa95e1d98e6780efe5c444a2a27575c/eval/mtp_decode.py) 供版本定位。这里冻结原生 MTP，只实现推理门控，不含其 §3.3 的训练。PACER 训练块级预验证模块，使用递增阈值。固定步长、可变步长、允许提前锁定和去掉继续价值都要在同一执行后端比较。
- **设备执行已有高效实现。** [Hibana 的深度代码](https://github.com/sharar-project/hibana/blob/c572dd1b2a811ffab69172aa747e35649d409a8e/hibana/engine/depth.py) 从过去的接受与实际测试数量估计下一轮，未被验证的位置不能当成拒绝。[ForeSpark 的实现](https://github.com/facebookresearch/ForeSpark) 调度并行草拟和跨请求验证。HybridSpec 加入路由纠正。已有这些工作后，单凭使用 Graph、查延迟表或预测长度，无法支持方法创新。
- 最值得检验的是在可见信息约束下，以实测增量检查成本共同选择“直接锁定”与“下一次观测时点”。若真实收据不能显示优于强固定间隔、优化 SVIP 和完整分组门控，论文应把可重复的负结果、执行瓶颈和分布偏移作为主要发现。离线事后最优值不构成在线增益证据。
