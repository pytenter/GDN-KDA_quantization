# Qwen3.5-4B 双卡扩大复核

[结果与数据](../../../results/gdn_4b_m1_32_20261221_2314/) · [实验报告](../../../results/gdn_4b_m1_32_20261221_2314/REPORT.md) · [复跑命令](../../../results/gdn_4b_m1_32_20261221_2314/REPRODUCE.md) · [原始 4B 部署](../gdn_4b_transfer_20261221_2040/)

沿用 9B 的 C5-11 预测器、标准化、线性价格、两个补一枚开关和逐枚判断，使用 4B 原生 MTP。两卡独立 TP1、batch 1，同题同卡。目标与草稿都保留完整历史，使用 ReplaySSM 32 槽和 32 路分组 Split-KV。

| 阶段 | 入口与核验 |
|---|---|
| 准备 | [checkmodel.py](checkmodel.py) 核对指定权重。[prep32.py](prep32.py) 按冻结题单重建输入，校验文本、token 摘要和上轮样本隔离。 |
| 适配 | [adapt.py](adapt.py) 验证冻结参数和旧源码，仅修改独立副本。[online3.patch](online3.patch) 记录与上一版的差异。[src/online3.py](src/online3.py) 是实际运行版本。 |
| 双卡执行 | [launch32.py](launch32.py) 按 [原队列](../../../results/gdn_4b_m1_32_20261221_2314/plan/jobs_224.csv) 运行。[execute.sh](execute.sh) 管理单卡锁、身份与独立缓存。[auto32.py](auto32.py) 在两卡短测通过后启动正式阶段，按摘要续跑。 |
| 正确性与导出 | [validation.py](validation.py) 逐 token 比对，[ringcheck.py](ringcheck.py) 核对资格检查中的回滚与环形状态。[export32.py](export32.py) 仅导出指定字段。 |

公开代码依赖先前的私有运行树。CPU 复算只需仓库内的脱敏记录和 NumPy。GPU 复跑时，入口 [replay.sh](replay.sh) 从同一仓库的结果目录读取题单。预热使用上轮两道已曝光题，正式请求按每卡 16 条 A1、96 条投机执行。

```bash
shasum -a 256 -c CHECKSUMS.sha256
```
