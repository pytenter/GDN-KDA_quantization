# C9-11 重复率审计

这是独立的正确性诊断。原始提示、私有权重、逐轮模型中间量及运行环境继续保存在授权机器上。没有把额外请求加入自然生成或成本正式样本。

[公开复核入口](../../../../results/gdn_mtp_component_selection_20261217_2025/repetition_audit/README.md)只需要脱敏记录。以下为具备原始私有运行目录时使用的完整流程。独立单层复现需要设置 `GDN_RUNTIME_ROOT`，完整步骤使用原服务器上的 GPU 锁。

## 私有环境复算

在项目根目录使用安装了 NumPy 的 Python 3。要求同名私有 run 中有 main1、repetition_audit 下的 rep1、rep2、rep3 和 rep_mm1。对原 run 只读。

```bash
export I=gdn_mtp_component_selection_20261217_2025
export N="$PWD/deployment_variants/20261217/$I" B="$PWD/run/$I" A="$PWD/results/$I"
export H="$B/main1" Q="$B/repetition_audit" SNAP="$A" PYTHONDONTWRITEBYTECODE=1
cd "$N/repetition_audit"
python3 -B cpu.py
python3 -B extra.py
python3 -B check_shared.py
python3 -B repeated_rounds.py
python3 -B gpu_check.py rep1
python3 -B compare_precision.py rep2
python3 -B check_examples.py rep3
```

四元重复的复算可对正式 receipts 执行。最早的 CPU 排查用的是进度快照中的同一批自然生成，正式数据集上再次核对。保留前缀时取较短一侧的长度，前 256、1024 的比较也受该长度限制。循环诊断用前文是否出现过刚刚输出的最后 128 个 token 作为本轮起始标签，只对已输出内容做匹配，允许重叠。调度时间取本轮与上一轮完成之间的间隔，不能替代主实验流式吞吐。

## GPU 诊断复现

使用原服务器、原 main1、原运行时和空闲 RTX 4090。每次用全新名字，在本地构建副本。保留原始协议文件和上一次结果。以下三条只生成文件。

```bash
python3 -B build_probe.py replay_check
python3 -B precision_probe.py precision_short
python3 -B build_examples.py precision_natural
```

将上述三个私有副本从 Q 下分别复制到授权服务器实验根目录下的同名新目录。原机实验根目录与 main1 同级包含这些目录。每次只对一个新目录执行下列命令，使用 Bash。replay_check 对应 rep1，precision_short 对应 rep2，precision_natural 对应 rep3。rep1 与 rep2 先后使用 GPU 0，rep3 使用 GPU 1。

```bash
set -euo pipefail
umask 077
# 在实验根目录运行。后两项分别换成 precision_short 0 div 和 precision_natural 1 precision
set -- replay_check 0 div
(cd main1 && sha256sum --quiet -c frozen.sha256)
cd "$1"
test ! -e frozen.sha256 && test ! -e out
cp ../main1/selected.pt .
find . -type f | LC_ALL=C sort | xargs sha256sum > "../$1.sha"
mv "../$1.sha" frozen.sha256
sha256sum --quiet -c frozen.sha256
mkdir cache
cp -a "../main1/cache/$2" cache/
rc=0
bash run.sh probe "$2" "$3" 0 "$(sha256sum frozen.sha256|cut -d' ' -f1)" >probe.log 2>&1 || rc=$?
echo "$rc" > probe.rc
test "$rc" = 0
```

独立 GEMM 复现只依赖 rep1 对应的首轮记录、原模型及原环境。将 isolated.py 和 isolated.sh 放入同级新目录，若复制的目录叫 replay_check，将脚本最后一行的 ../rep1 改为 ../replay_check。GPU 0 空闲时执行 `bash isolated.sh`，输出 comparison.json。

rep1 的验证记录优先使用 fork_live 中在草稿延伸前克隆的 logits、验证内的 logit_top2、候选和实际交付。不要使用延伸后读取的旧探针 argmax 字段。rep2 在验证出口保存了 verify_argmax。rep2 的短测只核验实际使用的宽度，rep3 在创建目标引擎前安装探针，检查所有目标层和实际宽度的捕图证据。两轮都只在目标验证的 decoder layer 内临时关闭 BF16 降精度归约，恢复后继续原有草稿和预填充路径。不把诊断吞吐作为正式结果。
