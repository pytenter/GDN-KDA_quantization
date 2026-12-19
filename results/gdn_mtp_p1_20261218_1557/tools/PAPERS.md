# 论文规则在原生 NEXTN 上的适配

每项仅替换停止决策。模型和草稿延伸、全历史、验证、接受、提交、长度上限与 R0 共用。所有对比都用本轮同题同卡计时。

## SVIP

[EMNLP 2025 论文](https://aclanthology.org/2025.emnlp-main.844/)用熵控制深度。[作者实现](https://github.com/geralt-targaryen/svip/blob/0cd912e573551d900fcac813b5e21ec35f73bceb/vanilla-sd/eval_specbench.py#L164)的 vanilla 路径还有 0.15 系数。这里沿用项目 R0 的全词表自然熵，严格超过阈值就连同触发枚一起送验。S 使用 0.8623298687114018，S-fast 按原开发折外冻结值，8K 为 1.6，32K 为 2.4。弱阈值 H>0.09 仅在 R0 历史记录可查。S+1 属于项目消融，触发后多提一枚，最多 15 枚。三种阈值来源分开记录。

## Draft & Verify

[ACL 2024 论文](https://aclanthology.org/2024.acl-long.607/) §3.4 的逐请求反馈替代作者跳层模型，用原生 MTP 的未加温 top-1 概率。γ 从 0.6 起，严格小于才连同当前枚停止。L 只数接受草稿。首轮 r=L/k，之后与上轮各占一半。r≤α 时上调，其他情况下下调，候选步长 0.01，最终只采用一步变化的 10%。[作者代码](https://github.com/dilab-zju/self-speculative-decoding/blob/688db8b74a782af21777b7ad5aeb399d7eb26faf/decoding.py#L159-L168)使用初始平滑值、严格小于与满深度保持分支。主版本按委托的论文式更新。自然请求独立反馈。同前缀仅使用来源在该点之前的连续反馈，给定来源历史的反事实对照不能当作自身在线调度。

## SpecDec++

[COLM 2025 论文](https://openreview.net/pdf?id=Y131N9fUbU)的条件接受概率由独立分类头输出。[残差块](https://github.com/Kaffaljidhmah2/SpecDec_pp/blob/9c52edcfe3542fde89be4623840843a8925dee06/specdec_pp/wrap_model.py#L16-L32)为 x+SiLU(Wx+b)，D=3 的三次调用共享参数。[作者生成代码](https://github.com/Kaffaljidhmah2/SpecDec_pp/blob/9c52edcfe3542fde89be4623840843a8925dee06/specdec_pp/hf_generation.py#L697-L725)跳过起始枚概率。这里从 m=2 起，用生成 m 时已经算出的隐藏向量预测 m−1 是否通过，类别 1 表示接受。只对条件概率连乘，在设备累积 FP32，1−p>h 时保留 m 同验。第一枚没有有效读回，最后一枚强制到顶。A 的预测本身就是累计生存率，仅做前缀最小约束。

[作者仓库](https://github.com/Kaffaljidhmah2/SpecDec_pp/tree/9c52edcfe3542fde89be4623840843a8925dee06)训练含 0.15 的目标 token 混入。NEXTN 的初始隐状态与接受前缀更新绑定，直接混入将改变下一轮草稿可见的信息。因此本轮仅用真实连续贪心链监督，按草稿位置保留到首拒，未消费位置遮蔽，拒绝权重 6，接受权重 1。按训练题折外留出选择，价格使用部署深度表、分段修正及预测器含读回成本。代理中短链的下一轮沿用采集轨迹，部署时重置并按自身每轮实际结果演进。
