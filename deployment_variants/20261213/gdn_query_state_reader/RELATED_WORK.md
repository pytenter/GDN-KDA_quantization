# 相关方法与本实验的对应关系

| 工作 | 原文实现和实验设计 | 本实验使用的部分 |
| --- | --- | --- |
| ReaDy | 从已提交的目标递归状态读取上下文。式 (3) 用当前草稿位置的表示生成低秩 query，并在 value 侧再投影。消融区分相对 RMS 归一化和附加 log 尺度。公开 checkpoint 在 Qwen3.8-27B 的第 30、62 层取 rank 8，读出加到 DSpark 草稿的残差里。论文先拟合 reader，再联合训练草稿的 LoRA。 | R1–R6 也读取已提交状态，用位置分开的四个 query。此处的低秩正交基底、RMS 和小型接受概率头只控制原生 MTP 的深度。模型和 MTP 权重冻结。 |
| ForeSpark | 预测起草前对各起草位置、候选长度的前缀生存率，再把概率与分阶段时延放进联合预算和调度。它区分逐位置条件概率与连续接受概率。 | 四个追加位置在第三枚草稿之后预测。保存删失掩码和条件接受率。请求、轮次与验证算法维持固定，优化目标为预期提交量除以本机拟合的轮耗时。 |
| DLoop v2 | 一个草稿块完成后，把该块实际候选的词表归一化 log-prob 相加。高于门限可再起草一个块，全部候选最后一起验证。公开发布训练和评测入口。Qwen3.5-9B 原生 MTP 的实验使用三枚一块，另有 loop-aware 训练。 | 在已测的 k=3–7 范围只允许一块或两块，动作是 3 和 6。门限仅从开发折拟合。原生草稿保持冻结。 |
| PACER | 在草稿阶段做轻量块级预验证，按接受风险决定怎样继续起草。原文同时讨论块级长度和草稿计算。 | 预验证信号用于理解本实验的早停问题。R1–R6 使用单次四位置联合概率预测，不接入 PACER 引擎。 |
| AdaEAGLE | 用已接受位置的 token embedding 和目标末层隐藏，走轻量 MLP 预报下一轮草稿长度，监督量来自固定已提交前缀的接受长度。 | E 使用已处理的目标隐藏，F 加入前三枚草稿的因果特征。比较量是每轮实际提交和实测时延。 |
| How Linear Attention Remembers | 在预训练 GDN/GLA 和混合架构上用成对内容与状态干预，检验递归记忆中 key–value 关联、写入覆盖和容量。 | 用同 split、同长度带、不同题的 state/query 打乱做信息归因。阅读器以实际接受结果为监督。 |
| ReplaySSM | 推迟重型 checkpoint 写入，维护一段 replay records。正文和附录 B 分别描述输出计算、接受前缀提交及包含原始 value 的两精度记录版本。 | 从当前物理 checkpoint 和已提交的 BF16 raw K/V、FP32 decay/beta 逐项恢复逻辑 FP32 状态，再查询；窗口固定 16。保存的缓存更新量只用于 R0 的旧统计量。 |

[ReaDy 论文 §3–4](https://arxiv.org/html/2610.20503) · [公开 reader、推理 kernel 与核验](https://github.com/StartLuxLabs/ReaDy) · [ForeSpark §5](https://arxiv.org/html/2611.13442) · [DLoop v2 §3 和表 A6](https://arxiv.org/html/2610.07659v2) · [DLoop 公开训练与评测](https://github.com/naver-ai/DLoop) · [PACER 原文](https://arxiv.org/html/2602.01274) · [AdaEAGLE §3.2–3.3](https://arxiv.org/html/2412.18910) · [How Linear Attention Remembers §2–4](https://arxiv.org/html/2609.33093) · [ReplaySSM 附录 B](https://arxiv.org/html/2610.13778#A2)

论文中的 ReaDy gather 16.388 → 4.622 µs、reader 65.519 → 47.094 µs 来自 B200 的独立算子分析。本实验的 kernel 把精确 replay 递推和 query 投影放在同一 Triton 调用，RTX 4090 上的同步时延另有实际测量。

Hibana 对照沿用式 (2) 的已结束轮次条件接受率 EMA 和训练折成本斜率。SVIP 对照只在已经产生的候选上检查完整词表熵，按前三枚之后逐枚决策。后续草稿的熵仅供该对照使用，A–P 的输入在第三枚草稿之后封存。两者都在当前 k=3–7 的共同深度范围内。 [Hibana §3.3.1](https://arxiv.org/html/2611.10469#S3.SS3.SSS1) · [SVIP §2.2](https://aclanthology.org/2025.emnlp-main.844.pdf)
