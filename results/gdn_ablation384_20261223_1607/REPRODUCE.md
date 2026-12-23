# 复现与审计

基准为 pytenter/GDN-KDA_quantization `bb4bff9792fa0a50ff3f4f74e4e292d721cc71e4`。本目录是独立补测，使用 32 道已曝光开发题。旧版只用于核对代码、参数、输入和同卡 A1，速度全部重新计时。

## 无 GPU 复算

从仓库根目录运行以下命令。独立复算需要 Python 3.11 以上和 NumPy。使用 `plan/` 下的校验器，复算只依赖本地仓库数据。原始记录在私有机器。脱敏分包与逐轮文件保留压缩形式。所有正式方法和遍次都必须同时存在。

```bash
export REPO="$(git rev-parse --show-toplevel)"
cd "$REPO/results/gdn_ablation384_20261223_1607"
shasum -a 256 -c CHECKSUMS.sha256
export OPENBLAS_NUM_THREADS=1
python3 -B plan/check_384.py --repo "$REPO"
python3 -B plan/policy_ref.py
d=$(mktemp -d)
python3 -B plan/paired_384.py --repo "$REPO" --csv receipts_384.csv --out "$d/effects.csv"
diff -q "$d/effects.csv" check_effects.csv  # 相同 NumPy 环境可逐字节比较
python3 -B scripts/audit_repo.py "$REPO"
python3 -B scripts/analyze.py
python3 -B scripts/hardware.py
python3 -B scripts/report.py
pdflatex -output-directory="$d" -interaction=nonstopmode -halt-on-error paper.tex
```

任务包脚本只写新文件。独立脚本从 data/packets.csv.gz 还原首包后计时，以请求结束为截止点，最后一次非空包与流关闭之间的时间保留在分母里。从 data/rounds.csv.gz 逐轮重建动作、验证宽度、交付量和等待。用各卡、各档总量重建统计，再跟 check_effects.csv 逐格比较。检查校验和应在重算前执行，重写的数值文件可能因 NumPy 版本导致末位不同。

## 私有环境

继续使用上面的 REPO 变量，从本结果目录运行。部署脚本见[实验代码](../../deployment_variants/20261223/gdn_ablation384_20261223_1607/)。本轮正式记录已归档，复算这些记录无需运行以下 GPU 命令。

前提是原始 4B 512 目录、9B P1 formal、4B 224、SGLang 环境和权重仍在。旧 4B 的 base.sh 应定义 W、LAST、O、V、M 和 PY。W 指向 512 私有部署，LAST 指向 224，O 指向 P1 formal，M 是 4B，9B 在 V/models/Qwen3.5-9B。不得将这些目录打包。保持卡序和原 GPU 锁。发布时将部署脚本放在独立的 deployment_variants 目录，整理了文件尾空行和复现说明，保留所有数值和方法逻辑。以下命令限在新目录，不能指向本轮已完成目录。

```bash
set -euo pipefail
umask 077
export SOURCE="$PWD"
export ROOT=/absolute/path/to/new_run
export PRE=/absolute/path/to/gdn_4b_512_20261223_1354
: "${STRICT:?original training-side strict.npz}"
mkdir "$ROOT"
cp -R "$REPO/deployment_variants/20261223/gdn_ablation384_20261223_1607/code" plan "$ROOT"/
mkdir -p "$ROOT"/{ops,checks,release}
printf '%s\n' "$PRE" > "$ROOT/ops/origin"
python3 -B plan/check_384.py --repo "$REPO"
python3 -B plan/policy_ref.py --repo "$REPO" --strict "$STRICT" --out "$ROOT/static_curves.json"
cp "$REPO/results/gdn_mtp_p1_20261218_1557/tools/inputs/runtime.sha256" "$ROOT/ops/"
source "$PRE/base.sh"
cd "$ROOT"
export PRE="$W"
for m in 9B 4B; do
  p="$M"
  if [ "$m" = 9B ]; then p="$V/models/Qwen3.5-9B"; fi
  (cd "$p"; sha256sum --quiet -c "$SOURCE/data/$m.sha256")
  cp "$SOURCE/data/$m.sha256" "checks/$m.sha256"
done
"$PY" -B code/setup384.py
"$PY" -B code/patch384.py
tmux new -ds abl384mon "cd $ROOT; bash code/watch.sh"
for i in 0 1; do
  tmux new -ds abl384q$i "cd $ROOT; bash code/start.sh 4B $i qual"
done
tmux new -ds abl384auto "cd $ROOT; bash code/after_qual.sh >>ops/auto.log 2>&1"
```

复现时先验证权重清单与 data/9B.sha256、data/4B.sha256 中的同名文件一致。首次工程预检额外做过一版 9B 资格测试，发现了 0.4 人工平局的舍入问题。上述命令只运行最终修复版。9B 与 4B 分别用原资格题和原同卡 AR 的前 64 与 96 枚。两模型资格通过后再启动正式阶段，同卡 9B 全部完成退出后才启动 4B。两个模型各卡独立缓存，原生执行脚本使用原 GPU 锁。每次启动封存清单都应与源文件一致。每个进程只在同卡同题的生成请求结束后才读 A1 作为核对。原始命令及逐卡进度保存在 ops/timeline 与私有日志。

```bash
cd "$ROOT"
bash code/progress.sh
tmux ls
# 若断线后确认正式调度和引擎均已退出，先检查日志和校验和
sha256sum -c --quiet checks/sealed
# 仅在未全部完成且排除错误原因后恢复，原子收据按原协议核验
tmux new -ds abl384recover "cd $ROOT; bash code/dispatch.sh >>ops/recover.log 2>&1"
# 全部完成后可在授权机单独重做只读原始数据核验与脱敏导出
export PRE="$(cat ops/origin)"
source "$PRE/base.sh"
cd "$ROOT"
"$PY" -B code/export384.py
"$PY" -B code/evidence.py
```

不要重建已封存运行的 plans 或 protocol。若首次资格失败，只保留失败证据并在独立副本重新核验。恢复不按耗时删除收据，未产生完整收据的孤立轮表留在私有目录。每个 job_id 绑定同一配置清单、原始提示摘要和 A1。release 只取白名单字段，复制到本地 data/，将 receipts_384.csv 移至实验根目录后再运行 CPU 复算。授权机保留标识、原始输出、候选、模型及逐轮含敏感字段的日志。
