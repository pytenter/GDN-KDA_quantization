# PRO 6000 4K / 8K vLLM · 早期矩阵快照

正式矩阵当时记录 45/216 次有效计时，6 条容量拒绝、2 条 OOM、163 条待运行。该快照对应早期验证实现。
[更新后的 batch 64](../pro6000_batch64/README.md)和 [batch 128](../pro6000_batch128/README.md)给出后续六路配对结果及版本说明。

[逐轮表](timing.csv) · [完成状态](export.json) · [汇总](summary.json) · [硬件](hardware.csv) · [资格核验](qualification/) · [启动命令](../../deployment_variants/20261207/pro6000_vllm_lq/README.md)

[此阶段的 GDN 验证版本](source/gdn_verify.py)与表中计时对应。公开逐轮表从原始收据导出。
[服务端的原汇总命令](../../deployment_variants/20261207/pro6000_vllm_lq/EXPORT.md)依赖保存在原实验环境中的完整收据。
