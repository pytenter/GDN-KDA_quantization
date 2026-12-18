# GDN 的 P0 数值一致性复验

本目录记录 Qwen3.5-9B 原生 MTP 和 ReplaySSM 在 TP1、batch 1、普通 RTX 4090 上的隔离实验。四组为单位置 AR、固定 3 枚草稿、C5-11 和 C9-11。实验内的 `svip-plus` 仅用于复现两条历史对照，正式面板不含它。选择控制器、参数、EOS、草稿延伸及预测头沿用 `gdn_mtp_component_selection_20261217_2025/main1`。只读已曝光的 64 道开放书本题。没有从远程题库重新下载或切分数据。

[中文报告](../../../results/gdn_mtp_p0_20261218_1055/REPORT.md) · [逐题结果和首差](../../../results/gdn_mtp_p0_20261218_1055/README.md)

## 本地复算

从仓库根目录执行。只读取脱敏收据，建议 Python 3.12，无需模型、CUDA 或额外依赖。

```bash
id=gdn_mtp_p0_20261218_1055
tools=deployment_variants/20261218/$id
result=results/$id
out=$(mktemp -d)
python3 -B "$tools/summarize.py" "$result/receipts" "$out"
python3 -B "$tools/counts.py" "$result/receipts" "$out"
cp -R "$result/receipts" "$out/"
python3 -B "$tools/report.py" "$out"
diff -u "$result/REPORT.md" "$out/REPORT.md"
echo "$out"
```

`summarize.py` 校验收据清单、输入输出表和逐轮三元组，重算吞吐、四元组重复率及同卡对比。`counts.py` 核对分折换卡、内核实际捕获宽度和逐次相同前缀比较，按题整组重采样，两张卡的同一题始终一起抽取。`kln.jsonl` 每行依次为题号、方法和逐轮 [提议 k，连续接受 L，实际交付 N]。末轮可能因 EOS 或上限裁剪，N 可以小于 L+1。首包单独计算。

## 私有环境重跑

需要原租机上的冻结源码、原始运行记录、模型和运行环境。参考提交 `e1fbb66c4cc851b177d036813e69baf4b150a2de` 只包含可公开部分，不能替代这些前置件。将本目录和结果目录放在可读位置，从仓库根目录运行下面的命令。设置 `P0_PARENT` 指向包含旧实验目录的父目录，`GDN_RUNTIME_ROOT` 指向已有运行时根目录，`P0_TORCH_PYTHON` 指向带 PyTorch 的 Python 解释器。三个变量均使用绝对路径。新目录须与旧实验目录同级，不要与在跑的实例共享输出和 tmux 名字。

```bash
set -eu
umask 077
id=gdn_mtp_p0_20261218_1055
src=deployment_variants/20261218/$id
rcpt=results/$id/receipts
export GDN_RUNTIME_ROOT P0_TORCH_PYTHON P0_PARENT
new=$(mktemp -d "$P0_PARENT/gdn_mtp_p0_repeat_XXXXXXXX")
mkdir "$new/tools"
cp "$src/"*.{py,inc,sh} "$src/reference.json" "$new/tools/"
cp "$rcpt/"{weights,runtime}.sha256 "$new/"
cd "$new"
tmux new-session -d -e "GDN_RUNTIME_ROOT=$GDN_RUNTIME_ROOT" -e "P0_TORCH_PYTHON=$P0_TORCH_PYTHON" -s "repro-$(basename "$new")" 'bash tools/rerun.sh >repro.log 2>&1; echo $? >repro.rc'
echo "$new"
```

用 Bash 运行。`rerun.sh` 为一次独立复验的入口，会重新触发整轮 GPU 实验，只在确实需要重跑且双卡可用时执行。入口复现修正后的探针，跳过历史上已经修复的 AR 探针失败。GPU 任务沿用原版 `run.sh` 的设备 UUID、显存空闲和排他锁检查，各进程独立捕图。`frozen.sh` 只构建新副本，`entry.sh` 启动冻结后的任务。每个子目录内 `driver.log`、`driver.rc`、各引擎的日志和 `out/<task>/complete.json` 记录真实完成情况。复验退出码由 `repro.rc` 记录，阶段门控见 `gate.log`、`gate.rc`。同一副本不会自动覆盖失败记录。单个任务中断后，先核对已无运行中的同名任务及历史错误，保留原日志，再在对应副本按设备号运行 `bash resume.sh 0` 或 `bash resume.sh 1`。运行器跳过有完整完成记录的引擎并核验已存在的请求。不要把未通过独立核验的目录用于汇总。

私有原始结果的只读复核与导出命令如下。分析程序仅在新实验目录内生成派生文件。原始日志、原始 token 和张量不进入本地结果目录。

```bash
cd "$new"
old="$P0_PARENT/gdn_mtp_component_selection_20261217_2025"
for t in rep2 rep3; do
  python3 -B tools/check_private_ar.py "$old" "$t" | cmp - "$t.json"
done
for t in short long panel; do
  python3 -B tools/panel_check.py "${t}0" "${t}1"
  python3 -B tools/independent.py "${t}0" "${t}1"
done
python3 -B tools/collect.py "review_$(date -u +%Y%m%dT%H%M%SZ)"
```

## 数值改动及核验范围

- `build.py` 在新目录替换真实加载的目标路径。`numeric.py` 固定目标投影和 LM head 的矩阵乘归约顺序并统一门控 RMS 的块大小。寄存器 tile 未用行掩码处理，不扩展实际请求行。预填充和 MTP 不使用这些替换。
- `align_attention.py` 使用绝对逻辑位置固定 32 路历史 KV 的分块，按因果范围读页表和新后缀。普通 AR 单行，验证 2 至 16 行。同一位置的算术归组不随当前草稿长度改变。草稿自身的全历史读取不变。
- `coherent.py` 在一个验证 kernel 内从 FP32 检查点按相同次序处理有效环记录和候选。合并只处理已提交记录。原引擎按接受长度移动指针，拒绝的后缀不进入有效前缀。普通解码走单位置入口，原环的 K 和 D 缓冲保存原始 K 和 V，另存 beta。无跨请求持久化的目标浮点副本。
- `strict.py` 在目标返回后克隆完整有效 logits，使用全词表 argmax 判断提交，保留并列项数。`cross.inc` 生成同快照宽度扫描、负对照及合并试验。`compare.py` 比较私有张量，`summarize_diag.py`、`evidence.py` 独立核验位置、游标与首差。`test_probe.py` 仅做 CPU 检查，`unit_gpu.py` 使用合成输入检查分组不变性和 FP32 参考偏差。正式性能路径关闭重型探针。
- `dry.py` 复核 512 个三元键。`order.py` 在每卡以 8 道题为块交替运行 AR 和投机引擎，同题投机方法轮换顺序，第二轮交换物理卡。`panel_check.py` 与 `independent.py` 从私有逐题和逐轮记录各自复算。`paired_cost.py` 仅当两次首包及里程碑包的末位置、整个前缀 token 都一致时纳入同前缀窗口。
- `archive.py` 与 `collect.py` 导出运行参数、模型指纹、源差异、脱敏判据及私有日志摘要。修复后仍沿用旧引擎命令行参数，具体数值路径须查 `manifest.json` 中每个任务的 `p0`、`calls`、源文件散列及补丁。


本机若保留原私有归档，可在本地复算后沿用同一目录及环境变量进行下列核验。它读取旧版已曝光题的原始 token 和计时，重算停止变化、长度和四元组重复比例。

```bash
python3 -B "$tools/historical_check.py" run/gdn_mtp_component_selection_20261217_2025/main1 "$out"
```

本次运行的 GPU 任务与收尾由服务器的 tmux 独立执行。`offline.sh` 是本次等待门控结束后进行只读复算并输出到新目录的脚本。它使用本次会话名。新一轮显式复验使用 `rerun.sh`，无需另开本次的离线进程。

公开版将部署机解释器和运行时目录改为环境变量，实际运行脚本摘要保存在收据中。公开文件的两张卡分别记为 `RTX4090-0` 和 `RTX4090-1`。私有环境重跑的原始输出和新导出可能含设备 UUID，公开共享前需替换标识并重新生成校验和。复算已有公开数据无需登录 GPU 服务器。
