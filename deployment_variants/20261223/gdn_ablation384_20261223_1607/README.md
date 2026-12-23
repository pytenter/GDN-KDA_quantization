# 9B 与 4B 双卡消融部署

[中文实验报告](../../../results/gdn_ablation384_20261223_1607/REPORT.md) · [复现与校验](../../../results/gdn_ablation384_20261223_1607/REPRODUCE.md) · [冻结任务清单](../../../results/gdn_ablation384_20261223_1607/plan/jobs_384.csv) · [上一轮部署](../gdn_4b_512_20261223_1354/)

基准提交为 `bb4bff9792fa0a50ff3f4f74e4e292d721cc71e4`。每张 RTX 4090 独立运行 TP1、batch 1，按原卡序完成 80 条 9B 和 112 条 4B 请求。两个模型共享冻结的 C5-11 主方法，4B 另测 M2 和原版 V3。

| 环节 | 入口 |
| --- | --- |
| 冻结参数、题单及同卡 A1 | [setup384.py](code/setup384.py) 分别检查模型清单和原始输出摘要，核对 M1 与 M2 的头及价格 |
| 隔离适配 | [patch384.py](code/patch384.py) 在原部署副本中接入 STATIC、TAU40、C500、NOLOCK，保留原 M1 的计算及验证路径 |
| 资格检查 | [checkgpu384.py](code/checkgpu384.py) 和 [verify384.py](code/verify384.py) 检查动作、因果提交、环形缓存、CUDA Graph 及同卡 AR 一致性 |
| 调度与恢复 | [after_qual.sh](code/after_qual.sh)、[dispatch.sh](code/dispatch.sh) 和 [start.sh](code/start.sh) 在资格通过后封存并执行两卡队列 |
| 进度与数据 | [progress.sh](code/progress.sh)、[export384.py](code/export384.py) 和 [evidence.py](code/evidence.py) 记录状态并导出脱敏结果 |

GPU 重放依赖原私有部署、权重、冻结参数与同卡参考。公开仓库中的 [CPU 复算脚本](../../../results/gdn_ablation384_20261223_1607/scripts/) 可在无 GPU 环境复核统计。实际运行源码与版本摘要见 [source_digests.json](../../../results/gdn_ablation384_20261223_1607/data/source_digests.json)。
