# Qwen3.5 双模型统一计分复现

## 离线复算

从本仓库根目录执行以下命令。需要 Python 3.11 或 3.12 和 NumPy。原服务器使用 NumPy 2.3.5。关闭 Python 的优化选项，保留脚本中的断言。复算仅在新目录中写入，不启动 GPU 任务。

```bash
set -euo pipefail
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1
release="$PWD/results/gdn_p1_p2_20261223_1846_r2"
work="$(mktemp -d)"
python3 -B deployment_variants/20261223/gdn_p1_p2_20261223_1846_r2/stage.py "$work/p12"
cd "$work/p12"
python3 -B GDN_P1_P2_4090/check_queue.py repo
python3 -B GDN_P1_P2_4090/policy_reference.py repo
python3 -B code/recheck.py sanitized
python3 -B code/replicate.py sanitized > "$work/independent.log"
python3 -B code/report12.py sanitized
cmp "$release/REPORT.md" sanitized/REPORT.md
cmp "$release/tables.tex" sanitized/tables.tex
```

[stage.py](../../deployment_variants/20261223/gdn_p1_p2_20261223_1846_r2/stage.py) 核查代码和结果两个目录各自的 CHECKSUMS.sha256，并按 configuration.json 中的摘要从仓库提取所需的历史基准文件。原任务书、其清单和现场生成的完整部署树仅在原环境保留，公开版沿用其摘要。ops/outer.sha256 记录运行时的私有目录布局。原始 CSV 保留未舍入精度，跨环境的末位浮点差异见[结果说明](README.md)。

recheck.py 从逐轮记录重算实际交付量、选深及读回次数，核验轨迹摘要、同题配对，再从流式包和终止时钟重建解码区间。replicate.py 独立计算逆时间比和区间。私有 GPU 审核另外逐 token 检查原始 A1、真实提交、候选、环形状态以及物理设备。公开侧复核限于脱敏证据和摘要。预检版只有资格记录，未启动正式计时。

## 服务器恢复

已完成的运行不重新分配任务。若意外中断，先检查会话和阶段状态。原始模型、A1 和每轮日志只在原授权设备。以下命令从私有批次目录运行。

```bash
tmux ls
cat status.json
python3 -B code/progress12.py
sha256sum -c --quiet ops/outer.sha256
# 仅在控制进程均已退出且任务不完整时，用同一冻结身份恢复
tmux new-session -d -s p12r2 "cd $PWD && bash code/run.sh >>ops/master.log 2>&1"
tmux new-session -d -s p12report "cd $PWD && bash code/finalize.sh >>ops/report.log 2>&1"
```

run.sh 使用进程锁，调用原任务包 pipeline.py。它先检查清单，再并发两个 adapter.py worker，卡内依次 9B、4B。正式放行要求四个资格进程全部通过；同题每遍独立使用 job_id、slot、repeat、card_sequence。同一声明和输入且原始收据、逐轮摘要均有效时自动跳过。技术重试留存时间线和原始日志，出现 A1 差异不会自动重跑掩盖。P1 审计成功后按预设判据自动决定是否启动 P2。

## 在原私有环境另建复现批次

仓库基准 27afd4f5fc51670a1729f20b8588a81b88268aa7。只从已核验的 384 批次继承原运行代码、固定参数、分卡、同卡原 A1 和模型绑定。先核查原控制环境与两模型权重。从上面生成的临时副本 p12 目录开始操作。DEST 必须是新目录。复算历史不需要执行任何新 GPU 请求。

```bash
set -eu -o pipefail
umask 077
export OLD=/path/to/original/gdn_ablation384_20261223_1607
export DEST=/path/to/new_batch
mkdir "$DEST"
cp -R code repo GDN_P1_P2_4090 "$DEST/"
mkdir "$DEST"/{ops,checks}
cp "$OLD/ops/origin" "$DEST/ops/"
(cd "$OLD" && sha256sum --quiet -c checks/sealed && sha256sum --quiet -c 9B/checksums && sha256sum --quiet -c 4B/checksums)
source "$(cat "$DEST/ops/origin")/base.sh"
cd "$DEST"
h="$DEST/repo/results/gdn_ablation384_20261223_1607/data"
(cd "$V/models/Qwen3.5-9B" && sha256sum --quiet -c "$h/9B.sha256")
(cd "$M" && sha256sum --quiet -c "$h/4B.sha256")
touch ops/weights_ok
(cd GDN_P1_P2_4090 && "$PY" -B check_queue.py ../repo && "$PY" -B policy_reference.py ../repo)
"$PY" -B code/prepare_batch.py
"$PY" -B code/seal.py
tmux new-session -d -s p12r2 "cd $PWD && bash code/run.sh >>ops/master.log 2>&1"
tmux new-session -d -s p12report "cd $PWD && bash code/finalize.sh >>ops/report.log 2>&1"
```

首次两卡使用独立资格批次验证标记前后的动作一致性，随后仅复用 Triton 编译缓存，模型图重新捕获。更换路径、重建代码或配置会生成不同指纹，不能与现有结果拼接。本批实际冻结的推理文件摘要及总控清单保存在 sanitized/configuration.json 和 sanitized/ops/。原计时完成后补充的报告与复算工具不改变推理部署。GPU 监控不进入生成进程。表格依赖 booktabs、graphicx。
