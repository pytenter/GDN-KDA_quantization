# Qwen3.5-4B · ReplaySSM 与 C5-11 自适应投机解码

[中文报告](../../../results/gdn_4b_transfer_20261221_2040/REPORT.md) · [换题复核](../../../results/gdn_4b_transfer_20261221_2040/T5_adaptive.csv) · [逐题数据](../../../results/gdn_4b_transfer_20261221_2040/T7_paired.csv) · [CPU 复算](../../../results/gdn_4b_transfer_20261221_2040/README.md)

本目录包含 4B 适配、原生固定深度扫描、同前缀回放、成本校准与换题复核代码。基于 9B P1 部署副本，保持预测器与停止逻辑冻结。M1 直接使用原价格，M2 仅更新线性硬件价格。

| 入口 | 用途 |
|---|---|
| [replay.sh](replay.sh)、[execute.sh](execute.sh) | 私有副本部署、单卡锁和引擎启动 |
| [prep4.py](prep4.py)、[verifyorig.py](verifyorig.py) | 重建指定的 16 道开发题并核对原文与输入 ID 摘要 |
| [src/weight4.py](src/weight4.py)、[src/runner.py](src/runner.py) | 原生 MTP 参数映射、共享嵌入和引擎参数 |
| [src/align_attention.py](src/align_attention.py)、[shardcheck.py](shardcheck.py) | 修复全遮罩分片的非有限值，独立对照历史实现 |
| [src/online3.py](src/online3.py)、[src/fork4.py](src/fork4.py) | 自然生成、状态恢复与各深度的真实执行 |
| [stage4.py](stage4.py)、[post4.py](post4.py)、[continue4.py](continue4.py) | 初筛、冻结固定深度、同前缀回放、重定价和复核 |
| [binding4.py](binding4.py)、[export4.py](export4.py)、[ledger4.py](ledger4.py) | 核验两种控制器的唯一改动，导出脱敏数据与运行状态 |

## CPU 核验

在仓库根目录运行以下命令，不占用 GPU。

```bash
(cd deployment_variants/20261221/gdn_4b_transfer_20261221_2040 && shasum -a 256 -c CHECKSUMS.sha256)
cd results/gdn_4b_transfer_20261221_2040
python3 -B verify_release.py
tmpdir=$(mktemp -d)
python3 -B recompute.py "$tmpdir"
python3 -B verify_release.py "$tmpdir"
```

## 授权机复跑

在本代码目录执行。启动脚本依赖同一份仓库中的 [4B 结果目录](../../../results/gdn_4b_transfer_20261221_2040/)，要求使用具备原有模型和数据权限的环境。仅做 CPU 复算时无需这些依赖。

项目基准版本为 c8033f6d3c70f5c4fac4a06613111e172de2b8a9。服务端依赖 P1 formal 冻结源文件与参数、原 P0 aligned2 运行时、P1 的开发题缓存和官方 4B 权重。部署前需按[模型清单](../../../results/gdn_4b_transfer_20261221_2040/data/model.json)校验本地已下载模型。复跑仅面向具有这些条件的授权机，不能只靠公开仓库恢复私有环境。不要指向已有运行目录。

```bash
export O=/absolute/path/to/gdn_mtp_p1_20261218_1557/formal
export V=/absolute/path/to/gdn_mtp_utility_v3_20261215
export M=/absolute/path/to/Qwen3.5-4B
export PY=/absolute/path/to/sglang-environment/bin/python
export W=/absolute/path/to/new-private-run
tmux new-session -d -s transfer4 -e O="$O" -e V="$V" -e M="$M" -e PY="$PY" -e W="$W" "bash '$PWD/replay.sh'"
```

启动脚本会复制原始 P1 工程、应用独立的运行文件、检查目标权重与输入、复核修正的短例，然后完成全部规定阶段。保留原有设备锁和 UUID 检查，两张卡使用独立端口和编译目录。已适配的代码放在 `src/`，未改动的依赖从原 P1 复制。为脱敏，复跑脚本用环境变量绑定模型和运行时目录。原运行的每一阶段代码摘要见[引擎与源码记录](../../../results/gdn_4b_transfer_20261221_2040/data/runs.json)。重跑从相同最终代码开始，任务名和运行哈希会与开发中的早期尝试不同。

中断时先检查 tmux、GPU 锁和 ops/。确认当前没有同名作业后，初筛调用 stage4.py scan 0 或 scan 1，双卡完成后用 stage4.py lock 固定结果。后半程调用 continue4.py p2fork p3cost，仅复用协议哈希相同、校验通过的收据。原始文件保留在各阶段 out/ 下。任何缺失、分叉或过期协议都会阻止有效排名。

若需从历史 9B 公开记录重建对照，在 4B 结果目录运行 `python3 -B ../../deployment_variants/20261221/gdn_4b_transfer_20261221_2040/compare9.py ../gdn_mtp_p1_20261218_1557`。这条命令会重新写入该目录下的 `data/9b_rounds.json`。
