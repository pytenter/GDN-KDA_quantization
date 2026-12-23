# Qwen3.5-4B 全深度补测部署

[中文报告](../../../results/gdn_4b_512_20261223_1354/REPORT.md) · [复跑与 CPU 核验](../../../results/gdn_4b_512_20261223_1354/REPRODUCE.md) · [上一轮部署](../../20261221/gdn_4b_m1_32_20261221_2314/)

基准提交为 `b660e474bee9fb9979ae50f25601a589472af04d`。两张 RTX 4090 各自 TP1、batch 1。保留 4B 原生 MTP、FP32 GDN、32 槽 ReplaySSM、完整 BF16 KV 和 32 路 Split-KV。每卡依次完成 6 条前置复测、256 条补测、6 条后置复测，另做 22 条资格检查。

| 阶段 | 入口与验证 |
|---|---|
| 部署 | [replay.sh](replay.sh) 从同一仓库的 [plan](../../../results/gdn_4b_512_20261223_1354/plan/) 读取分卡顺序。[checkmodel.py](checkmodel.py) 校验权重。 |
| 4B 分类头 | [setup_collect.py](setup_collect.py) 核验训练数据隔离。[train.sh](train.sh) 在测速前采集并训练独立的 [SpecDec++ 分类头](fit/train.py)。没有训练 C5-11、目标模型或 MTP。 |
| 方法绑定 | [bind512.py](bind512.py) 核验模型和价格并恢复真实分类路径。[src/online3.py](src/online3.py) 是实际运行的分派和解码代码。 |
| 调度与恢复 | [supervise.sh](supervise.sh) 启动 [audit512.py](audit512.py)。保留原依赖清单中的 [launch512.py](launch512.py)。两者的差异见[校验异常记录](../../../results/gdn_4b_512_20261223_1354/ANOMALIES.md)。 |
| 逐题核验 | [validation.py](validation.py) 和 [ring512.py](ring512.py) 检查输出和提交状态。[export512.py](export512.py) 导出脱敏收据。 |

GPU 重放依赖原有私有部署、训练划分、模型及同卡 A1 记录。公开数据支持独立 CPU 复算。发布版仅调整复跑和复算的目录引用，计时路径源码由环境摘要核对。
