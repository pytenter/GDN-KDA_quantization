# Qwen3.5-9B 与 4B 自适应 MTP 的统一边际价格实验

[中文报告](../../../results/gdn_p1_p2_20261223_1846_r2/REPORT.md) · [结果与明细](../../../results/gdn_p1_p2_20261223_1846_r2/) · [复算与私有部署说明](../../../results/gdn_p1_p2_20261223_1846_r2/REPRODUCE.md)

基准提交为 [27afd4f](https://github.com/pytenter/GDN-KDA_quantization/commit/27afd4f5fc51670a1729f20b8588a81b88268aa7)。本批继承[上一轮 384 条实验](../gdn_ablation384_20261223_1607/)的预测器、题单和物理分卡。P1 在同一计算路径比较原定价与统一价格。P2 根据 P1 的预设规则进入统一价格下的组件复核。

| 入口 | 用途 |
|---|---|
| [任务与判据](GDN_P1_P2_4090/pipeline.py) | 分阶段调度、同题配对和区间估计 |
| [P1 队列](GDN_P1_P2_4090/jobs_256.csv) 和 [P2 队列](GDN_P1_P2_4090/jobs_p2.csv) | 每阶段 256 条，双卡各 128 条 |
| [参考决策](GDN_P1_P2_4090/policy_reference.py) 和 [资格探针](code/probes.py) | 复核数值边界、提前锁定和一步补齐 |
| [部署适配](code/prepare_batch.py) 和 [引擎审计](code/audit_engine.py) | 在授权的上一轮部署副本上生成两阶段代码，核对动作与提交 |
| [调度入口](code/run.sh) 和 [执行适配器](code/adapter.py) | 私有 GPU 环境中的资格检查、计时与恢复 |
| [公开材料整理](stage.py) | 校验代码、结果与基准文件，在新目录还原离线复算布局 |
| [逐轮复核](code/recheck.py)、[独立统计](code/replicate.py) 和 [表格生成](code/report12.py) | 从脱敏结果重建计时、配对区间、报告与三线表 |

离线复算只需要当前仓库、Python 和 NumPy。公开目录保留原始运行脚本字节和脱敏统计。私有模型、原始提示、生成序列、GPU 标识和完整日志不随仓库发布。新加的 stage.py 只整理复算文件，不参与计时。
