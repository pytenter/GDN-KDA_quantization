# LeapQuant-B 提交量差距的同前缀核验

在 RTX PRO 6000 上复用原来 32 条 GDN 32K 提示和完整草稿 B 路径。原生 FP32 与 rank-4 INT8 W16 共享检查点 LeapQuant 分别执行真实 CUDA Graph 验证。每条提示重放同一份 FP32 自由生成的续写。每轮用真实拒绝采样器算接受数，再只提交同一个已归档 token，保持下一轮的前缀对齐。三枚草稿按来源交换，形成四组。共 2,496 个完整配对前缀，每条提示 78 个，缺失、固定草稿冲突及同一目标对共同因果前缀的 top-1 冲突均为 0。

| 目标状态 | FP32 来源的 MTP 草稿 | LeapQuant 来源的 MTP 草稿 |
| --- | ---: | ---: |
| FP32 | 3.369 | 3.164 |
| LeapQuant W16 | 3.267 | 3.284 |

单元格为原始验收的每轮可提交 token，包含目标模型提交的一个 token。正式自由生成差距是 3.346 对 3.248，每轮少 0.098。固定前缀重放里差距为 0.085，按提示重采样的 95% 区间为少 0.012 至 0.155。

目标预测受到量化影响。同一个前缀的第一个验证位置有 243/2,496 次 top-1 不同。保留 FP32 草稿只换 LeapQuant 目标，提交量下降 0.102。保留 LeapQuant 草稿只换 LeapQuant 目标，提交量增加 0.120。目标侧效应随草稿来源而变。

MTP 路径也变了。724/2,496 个相同前缀上的三枚草稿链不同。保留 FP32 目标只换 LeapQuant 来源的草稿，提交量下降 0.205。保留 LeapQuant 目标，只把草稿来源换成 LeapQuant，提交量增加 0.017。对两种条件取对称平均时，目标变化贡献 +0.009，草稿路径变化贡献 −0.094。按提示重采样的 95% 区间分别为 [−0.029, +0.051]、[−0.137, −0.054]。这个分解适用于当前的固定前缀和配置，MTP 草稿来源包括当前目标隐藏向量和先前的草稿 KV 历史。

首枚草稿被拒从 206/2,496 增到 271/2,496，即从 8.25% 到 10.86%。按生成位置推算，四个验证位置均在 W16 内的前缀平均少提交 0.084，到达或跨过 W16 边界的前缀少 0.087，差距没有集中在边界。另有真实自由生成例子，同一 17-token 续写前缀、同一草稿链 [3265, 309, 15625]，FP32 接受三枚，LeapQuant 第三枚改选 653，于是只接受两枚。 [逐前缀汇总](summary.json) · 历史实例保存在原运行目录的 `archived_examples.json` · [按提示重采样](prompt-resampling.json)

[GPU 与运行配置](../pro6000_vllm_lq_4k8k/hardware.csv) · [复现命令](../../deployment_variants/20261207/pro6000_gdn_acceptance/README.md)

[FP32 目标与 FP32 草稿的计数](../pro6000_gdn_mtp_split/acceptance-counts.jsonl.gz) · [FP32 目标与 LeapQuant 草稿的计数](../pro6000_gdn_mtp_split/acceptance-counts.jsonl.gz) · [LeapQuant 目标与 FP32 草稿的计数](../pro6000_gdn_mtp_split/acceptance-counts.jsonl.gz) · [LeapQuant 目标与 LeapQuant 草稿的计数](../pro6000_gdn_mtp_split/acceptance-counts.jsonl.gz)

[公开的历史四格接受计数](../pro6000_gdn_mtp_split/acceptance-counts.jsonl.gz)可与后续同前缀矩阵配对，完整候选与预测序列保存在服务器。
