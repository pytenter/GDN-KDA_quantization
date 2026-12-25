# Qwen3.5-9B / 4B 九档边际阈值实验

[结果索引](../../../results/gdn_tau_sensitivity_20261224_234555/INDEX.md) · [中文报告](../../../results/gdn_tau_sensitivity_20261224_234555/tables/REPORT.md) · [稳健性与决策开销](../../../results/gdn_tau_sensitivity_20261224_234555/SUPPLEMENT.zh.md)

从提交 `3d469c2c649abcedf51f02c653e73924dfcc5873` 对应的环境出发，本轮只改变 F1b 连续接受概率的边际阈值 `p12_tau`。在 0.20 至 0.60 间每 0.05 取一档。T40 沿用 `linearTau11`。保持统一的一步前瞻停止、原生 NEXTN 单链、最大深度 15、完整 KV 与贪心自然结束。每个输入都用本轮同卡 AR 作参照。

## 只用公开数据复算

在仓库根目录运行以下命令。使用 Python 3.10+ 和 NumPy，已在 Python 3.12 与 NumPy 1.26.4 下核验。

```bash
python3 -B deployment_variants/20261224/gdn_tau_sensitivity_20261224_234555/verify_release.py
```

脚本核验代码和结果摘要、任务顺序、每卡覆盖数、资格与阶段收据、历史 T40 摘要，再从 960 条公开计时重算五份统计表及逐项区间。补充报告和离线网页会在临时目录重建并比对。CPU 自测的合成数据只用于验证程序。公开文件含计数、时钟与审计摘要，复核原始 token 一致性还需要授权服务器上的逐条收据。

## 在已有私有部署中复现

两张普通 RTX 4090 分题运行。每卡 TP1、batch 1，使用项目版 SGLang 0.5.19、FP32 GDN、32 槽 ReplaySSM、BF16 权重与完整 KV、验证和延伸各 32 路 Split-KV、CUDA Graph。先执行短任务，再执行 SPEED-Bench 开发题。短任务最多 1,024 枚，长任务最多 4,096 枚。MT 第二轮绑定该模型在本轮同卡第一轮的 AR 输出。

新批次需在授权环境导出以下绝对路径。公开仓库不含私有运行时、权重、输入文本或编译缓存。

| 变量 | 指向 |
| --- | --- |
| PREVIOUS | 原 gdn_p1_p2_20261223_1846_r2 私有目录，含 manifest.private.json、deploy/P2/9B 与 deploy/P2/4B |
| CT_ORIGIN | 原 ops/origin 中含 base.sh 的目录 |
| AB4_PY | 原 SGLang 环境的 Python 可执行文件 |
| P2_DIR | gdn_tau40_p1p2_20261224_1040/P2 中含 private/messages.jsonl 的私有阶段目录，也可使用上一轮四基准 short 目录 |
| DATA_CACHE | 仅在未设置 P2_DIR 时用于按冻结摘要重建短任务输入 |
| RUN | 新批次私有目录。父目录须可写，不要预建批次目录 |

先检查已有会话、显卡和锁。仅对新批次使用以下入口。

```bash
set -euo pipefail
cd deployment_variants/20261224/gdn_tau_sensitivity_20261224_234555/TAU_Sensitivity
sha256sum --quiet -c CHECKSUMS.sha256
bash run_all.sh --prepare-only
bash launch.sh --resume
"$AB4_PY" -B status.py "$RUN"
```

任务队列见 [jobs.csv](TAU_Sensitivity/jobs.csv)。[tau9_spec.py](TAU_Sensitivity/tau9_spec.py) 固定阈值、决策与绑定，[bridge.py](TAU_Sensitivity/bridge.py) 核对部署来源。[run.py](TAU_Sensitivity/run.py) 执行资格检查、正式生成和审计。只有在对应进程退出、批次指纹一致后才可对该新批次使用同一 RUN 恢复。完成后可在相同工作目录核对原始收据和表格。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$AB4_PY" -B score.py "$RUN"
(cd "$RUN/tables" && sha256sum --quiet -c CHECKSUMS.sha256)
```

## 原批次的审计修复

短任务已生成 640 条时，聚合检查把 MT 第二轮请求数写成 80。冻结题单要求 8 场 × 2 个模型 × 10 组，共 160 条。现场在独立审计副本改正计数断言，按原收据核对并恢复后续阶段。生成路径、计时和统计分母均未修改。

- [审计补丁](audit.patch) 已应用到本目录的 [adapter.py](TAU_Sensitivity/runtime/short/adapter.py)。[恢复脚本](fix_audit.py) 只记录原批次的恢复操作，不应对新版目录再次执行。
- [原始工具包清单](original_package.sha256) 供来源比对。原始工具包 SHA-256 为 `776b2f5518ab90fd1ff7f8bfe7daa743902f508ae9a74a7e5cd3af28bd199ac8`。未包含原包两份任务说明。除该断言外，代码和数据文件均按原清单核对。发布版重建了执行清单，不能用来续跑原私有批次。
- [原始审核摘要](../../../results/gdn_tau_sensitivity_20261224_234555/audit/audit-verification.json) 和 [发布检查摘要](../../../results/gdn_tau_sensitivity_20261224_234555/audit/post.json) 保留事件记录。watch.py 和 checkpoint.py 用于观察原进程，check-public.py 用于在私有环境核验导出包。
