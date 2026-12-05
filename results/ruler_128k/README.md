# Ling KDA 的 RULER v1 128K

100 道 niah_multivalue、两组同输入配对。C 只读最近 4,096，D 由 prefill 尾部的 64 个 query 选旧块，加最近 2,048。目标模型处理完整 prompt，草稿使用原 MLA MTP。

C 和 D 的召回率均为 369/400，四值全对都为 72/100，100 对输出 token 相同。D 首次完整覆盖 335/394 条远处证据，平均每轮提交由 2.361 增至 2.475 token。整体耗时约 53.13 和 53.15 秒。

[逐题数字与证据覆盖](cases.jsonl) · [归档汇总](summary.json) · [从逐题文件复算](../summary.json) · [源码与复现](../../deployment_variants/20261205/ling_ruler_128k/)
