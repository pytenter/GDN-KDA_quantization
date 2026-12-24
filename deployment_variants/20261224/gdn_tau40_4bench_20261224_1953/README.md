# Qwen3.5-9B 与 4B 四基准 TAU40 组件消融

[中文报告](../../../results/gdn_tau40_4bench_20261224_1953/REPORT.md) · [结果与收据](../../../results/gdn_tau40_4bench_20261224_1953/) · [实验队列](TAU40_4Bench/jobs.csv) · [运行入口](TAU40_4Bench/run.py) · [统计实现](TAU40_4Bench/score.py)

## 公开复算

在仓库根目录运行，需要 Bash、Python 3.10+ 和 NumPy。已用 Python 3.12 和 NumPy 1.26.4 做本地复算。下列命令不会启动推理或下载数据。

```bash
C=deployment_variants/20261224/gdn_tau40_4bench_20261224_1953
python3 -B "$C/verify_release.py"
```

[核查脚本](verify_release.py) 校验文件摘要，从仓库恢复 14 个固定来源，重建短任务与长任务的运行脚本并与实测摘要、差异文件逐一比较。随后执行合成动作测试和 [独立复算](../../../results/gdn_tau40_4bench_20261224_1953/recount.py)，核对 4,160 条实测请求和四表共 778 行。公开环境的合成自检显示 `pinned private patch checked: False`，表示未读取私有模型部署。实际运行前已在私有环境检查该补丁。各阶段的 instrumentation.json 记录真实加载的代码摘要、验证图宽度、分片数、精度和动作检查。

## 实验实现与来源

[固定提交 73d2a32](https://github.com/pytenter/GDN-KDA_quantization/tree/73d2a32b052be243b74d43c7265fc42e3d7f0c23) 的 [14 项来源](TAU40_4Bench/sources.json) 已在本仓库，无需复制旧部署。运行脚本、队列和输入题号的内容与实测包一致。原始包清单保存在 [original_package.sha256](original_package.sha256)。发布包省去重复的上游文件和两份任务说明，重新生成了运行目录的文件清单。新部署的包摘要因此不同，历史收据保持原值。请勿用此公开版在原批次上续跑。

- [plan.py](TAU40_4Bench/plan.py) 核对 352 个样本、卡映射、任务和顺序。[bridge.py](TAU40_4Bench/bridge.py) 从原部署生成两个阶段的独立副本，校验原 r2 冻结参数、AR 历史、权重和本地输入。适配差异为 [short.patch](short.patch) 和 [speed.patch](speed.patch)。
- [run.py](TAU40_4Bench/run.py) 串行调度两个阶段，每阶段两卡独立执行 9B、4B。每卡每模型先生成新 AR，再逐题交错四个投机方法。两轮 MT-Bench 对话统一采用本轮同卡同模型第一轮 AR 的输出。[status.py](TAU40_4Bench/status.py) 只读查询进度。
- [score.py](TAU40_4Bench/score.py) 从私有批次校验真实请求、原始计时和动作。公开复算只需要脱敏后的逐请求计数、包和轮次。watch.py、checkpoint.py、pairs.py、interim.py 是本轮独立观察工具。follow.sh 和 release_cpu.py 对应原机的结束后核查与脱敏步骤，依赖私有环境脚本和运行目录，不参与计时。

| 组 | 引擎分派 | 决策特征 |
|---|---|---|
| AR | ar | aligned2 单位置普通解码 |
| FULL40 | linearTau11 | F1b 动态预测、提前锁定、一步补齐 |
| STATIC40 | linearStatic11 | 计算 F1b 后以冻结静态曲线覆盖，保留同步费用及统一停止 |
| NOLOCK40 | linno | 动态预测，关闭锁定和补齐 |
| NOEXT40 | linear | 动态预测，保留锁定，关闭补齐 |

## 私有环境复跑

仅用于有相同模型、SGLang 0.5.19、原两卡映射和私有 r2 材料的 Linux 环境。将 PREVIOUS 设为含 manifest.private.json 和 deploy/P2 的 gdn_p1_p2_20261223_1846_r2 根目录。P2_DIR 指向另一个批次 gdn_tau40_p1p2_20261224_1040 的短任务 P2 目录，含 private/messages.jsonl。CT_ORIGIN 指向原 base.sh 所在目录，AB4_PY 指向原推理环境的解释器，RUN 为仓库外不存在的私有绝对路径。原始 token、私有缓存、模型与主机配置不随仓库发布。

从仓库根目录执行。保留 REPO，使脚本按固定摘要读取本仓库的对应源码。新批次首次启动前检查两卡空闲，预检成功后才在 tmux 中调度。

```bash
set -euo pipefail
umask 077
export REPO="$PWD"
export PREVIOUS P2_DIR CT_ORIGIN AB4_PY RUN
cd deployment_variants/20261224/gdn_tau40_4bench_20261224_1953/TAU40_4Bench
sha256sum --quiet -c CHECKSUMS.sha256
bash run_all.sh --prepare-only
bash launch.sh --resume
"$AB4_PY" -B status.py "$RUN"
```

仅在同一新批次没有活动进程、协议和设备映射不变时再次使用 `bash launch.sh --resume`。完成后在该目录运行私有复核。

```bash
test -s "$RUN/DONE.json"
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 "$AB4_PY" -B score.py "$RUN"
(cd "$RUN/tables" && sha256sum -c CHECKSUMS.sha256)
```
