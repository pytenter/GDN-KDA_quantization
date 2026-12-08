# PRO 6000 快版 F 停止快照

本地保存停止前的 24 条有效计时及配置、回放、写回与停止收据。正式范围为 batch 32、GDN 和 KDA、4K 与 8K 的 B／旧 F／快 F。结果从实际提交 token 和同步墙钟计算。

- GDN 的 4K 和 8K 各完成三组、三轮。8K 的快 F／B 配对中位数为 0.967×，快 F／旧 F 为 1.163×。
- KDA 的 8K 各完成两轮。快 F／B 分别为 0.994× 和 0.974×。KDA 的 4K 仍在资格阶段，补测队列已停止。
- 新增的 GDN 候选共享是离线原型。以上计时属于前一版快 F。

[正式逐轮](timing.csv) · [配对汇总](summary.json) · 停止收据保存在原运行目录的 `logs/user-pause-20261207.json` · [候选共享原型](../../deployment_variants/20261207/pro6000_vllm_lq_fast_f_stage0/README.md)
