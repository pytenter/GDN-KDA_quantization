# 交给服务器端 Codex · 双 RTX 4090 正式主实验

请在我授权的原双 RTX 4090 服务器上，实际跑完 Qwen3.5-9B 和 4B 的 GDN 投机解码正式实验，补齐论文主表和 BanditSpec-4 公平性附表。允许无人值守运行。解压 GDN_Formal_4090.zip 到新私有工作目录，进入 GDN_Formal_4090，阅读 README.md，核对校验清单，直接完成环境定位、启动、监控、续跑、复算和交付。请跟进至验收通过。保留原部署、历史结果和旧论文表，不向 GitHub 或其他外部服务上传。

## 先锁定实验

- 主表固定八行，按 AR、Best Fixed (dev)、Draft & Verify、SpecDec++、SVIP、Online Window Optimization (OWO)、BanditSpec-15 (UCBSpec)、TAU40 (Ours) 排列。BanditSpec-4 用独立第九组同题计时，只进补充表。不要加入 S-fast、Utility-V3、消融或其他变体。
- 两卡同步工作，各自 TP1、batch 1。按题分卡，每张卡都有两种模型、五列负载和九组方法。每阶段每卡先 9B 后 4B。对每个模型先生成同卡 AR，再按 jobs.csv 平衡顺序测八个投机组。单次观测，包含冷启动、控制、回读和切图成本。禁止挑选最快重复或按结果调参。
- 短任务沿用已冻结的 P2 题单。MT-Bench 64 场双轮，每个模型的所有方法共用本次同卡 AR 第一轮历史。GSM8K、HumanEval 各 128 题，上限 1,024。长任务复用原 SPEED-Bench 高熵 open_books，8K 和 32K 各 32 题，上限 4,096。两阶段自动衔接。明确写为同一冻结题单的复测，不宣称新留出。
- 同一批次重测所有方法。之前 928 条 P1、另一台服务器 GPU 0 的五方法 Pilot、既有六行主表及此前 SPEED 计时都不能并入。开发选深不变，按五列顺序 9B 为 3/5/8/5/4，4B 为 3/5/7/5/5。TAU40 用 F1b、τ=0.40，核心配置以 README 和 protocol 为准。
- BanditSpec-15 和 BanditSpec-4 都用包内 UCBSpec 单链选深适配，每个请求重置，奖励、探索常数、反馈和计时路径相同。只把候选深度从 1–15 缩为 1–4，均升序各探一次后自适应。保留所有初始探索时间。禁止用旧 Pilot 的 ucbref 或删掉前若干轮替代。
- 预期每个模型每种方法 448 条。主表 7,168 条，补充 896 条，合计 8,064 条正式回执。每张卡 4,032 条，每模型 4,032 条。896 条为这批新测 AR，其余 7,168 条逐 token 核对 AR。预热与资格检查另计。

## 定位和启动

1. 在授权项目的私有运行盘找 gdn_p1_p2_20261223_1846_r2，确认其 manifest.private.json、ops/origin、deploy/P2 两种模型、两卡缓存与权重清单完整。将其父目录真实绝对路径赋给 RUNS。检查原 SGLang 0.5.19 环境、两卡均为普通 4090 且空闲、端口和磁盘充足。已有作业时等待，不终止他人进程。确认没有同一批次已在运行。
2. 优先复用原双卡环境和原始私有输入。oneclick.sh 可识别标准目录。若不在同一父目录，先按 README 导出 PREVIOUS、CT_ORIGIN、AB4_PY、P2_DIR、SPEED_DIR、PAPER9 和 PAPER4 中需要覆盖的值。AB4_PY 保留原虚拟环境 Python 路径。数据丢失时只允许用包内校验通过的同版本本地缓存复原。确认是迁移的完整私有部署才可在新批次显式设 NEW_HOST=1，两张卡都必须通过资格检查。
3. 如果该机器默认 GCC 9 缺少构建所需的 C++20 头，先使用机器已有的兼容 GCC/G++ 11 或原实验已验证的编译器并导出 CC、CXX 和 CUDAHOSTCXX。仅在已知捕图显存不足且源码匹配时可在开跑前统一设 GDN_COMPACT=1，两个阶段、两种模型、两张卡保持相同设置。不要关闭 CUDA Graph、减少可选深度或缩减生成上限。
4. 进入解压目录，核实 RUNS 后在同一 shell 执行以下命令。RUN 必须是未使用过的新路径。把 RUN 及实际环境变量记录在服务器私有区，供断线恢复使用。

```bash
set -euo pipefail
umask 077
: "${RUNS:?set to the absolute parent of the private r2 deployment}"
RUNS="$(realpath "$RUNS")"
sha256sum --quiet -c CHECKSUMS.sha256
python3 -B plan.py
export RUN="$RUNS/gdn_formal_4090_$(date +%Y%m%d_%H%M%S)"
bash oneclick.sh "$RUNS"
python3 -B status.py "$RUN"
```

5. 入口会先检查输入、排程和引擎，再通过独立 tmux 或 nohup 派发。查看同级 "$RUN.driver.log"、"$RUN/status.json" 和 "$RUN"/{short,speed}/ops。持续检查两卡进度、GPU 活动及错误。计数满额后还有审计与复算。断线后优先接回原批次。只有原驱动和工作进程都已退出、批次未完成且不存在数据或方法冲突时，恢复原环境与原 RUN，执行 `bash oneclick.sh "$RUNS" --resume`。不要同时起第二个任务。
6. 遇到普通路径问题先定位同摘要文件。出现 AR 分歧、越界、校验不符、显存不足、重复或缺失记录时先保留现场并诊断。禁止删除坏样本、跳过检查、补填或合并不同批次。必须改变编译、捕图或测量实现时，保留失败目录，统一更改后用全新 RUN 从头测，说明原因。若确实缺少私有文件，列出缺项和已查路径，不用通用推理替代。

## 完成与交付

读取 DONE.json。必须 verified=true、requests=8064、main=7168、supplementary=896、ar=896、speculative_matches=7168、per_gpu=4032。用原解释器复核原始回执和归档，再解包到空目录独立复算。可直接使用下列命令。

```bash
AB4_PY=$(python3 -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["python"])' "$RUN/identity.json")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$AB4_PY" -B score.py "$RUN"
check=$(mktemp -d "$RUN/verify.XXXXXXXX")
"$AB4_PY" -m zipfile -e "$RUN/GDN_Formal_4090_Results.zip" "$check"
cd "$check/GDN_Formal_4090_Results"
sha256sum --quiet -c CHECKSUMS.sha256
"$AB4_PY" -B recompute.py
sha256sum "$RUN/GDN_Formal_4090_Results.zip"
```

如有可用 LaTeX 环境，在复核副本中编译 paper.tex、TAU40_Main_Eight.tex 和 TAU40_Bandit_Fairness.tex，各跑两次 pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error。检查无缺行、溢出、误加粗或混入旧数值。保留可直接插入论文的三线表。若项目有明确的论文源文件，请在新副本接入主表和附表，保留旧稿。缺少 LaTeX 环境时交付源表并标明未编译，不要因此重跑 GPU。

用中文给出两张八行主表和两张补充表，五列负载加四基准等权综合倍率。每格给三位小数 tok/s 和相对 AR 倍率，标粗实测最快。报告 TAU40 对 Fixed、OWO、B15、B4 的配对收益和区间，以及 B4 相对 B15 的差异、探索占比、未进入后续 UCB 的请求数和两卡方向。说明动作范围与冷启动共同变化，不能单凭这个对照分离因果。标明短任务和长任务的上限、核验数、失败或重启及真实总用时。若有负结果完整保留。

交付 GDN_Formal_4090_Results.zip、REPORT.md、两份论文表源文件和可用的 PDF，给出路径及结果包 SHA-256。只交付脱敏成果。题面、输出文本、token ID、权重、设备 UUID、原始日志及私有路径清单留在服务器。
