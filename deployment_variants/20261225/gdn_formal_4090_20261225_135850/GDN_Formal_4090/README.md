# Qwen3.5 GDN · 双 RTX 4090 正式运行包

目标是用同一批新计时填完 9B、4B 的八行主表，并单独报告 BanditSpec-4。请把本目录中的 GDN_Formal_4090_Codex.md 交给有原私有部署访问权限的 Codex，或自行按下面的命令运行。入口会创建新目录，串接资格检查、双卡正式计时、逐轮审计、统计、出表和压缩归档。

## 最短启动方式

在原服务器的私有工作目录中解压，进入 GDN_Formal_4090。把 RUNS 设为真实私有 r2 运行目录的父目录。标准目录布局下，第一次只需执行以下命令。

```bash
export RUNS=/absolute/path/to/private_runs
export RUN="$(realpath "$RUNS")/gdn_formal_4090_$(date +%Y%m%d_%H%M%S)"
bash oneclick.sh "$RUNS"
python3 -B status.py "$RUN"
```

只在已有进程退出后续跑。恢复首次使用的环境变量，特别是原 RUN，执行 `bash oneclick.sh "$RUNS" --resume`。若只要验证运行包，在解压目录执行 `sha256sum --quiet -c CHECKSUMS.sha256` 和 `python3 -B selftest.py`。不设 PREVIOUS 时自检不需要 GPU、私有数据或模型。设置 PREVIOUS 时还会在临时目录验证引擎补丁并检查控制器反馈分支。自检的合成样本只驻留内存，不进入正式结果。

## 服务器条件

- Linux，Bash、GNU coreutils、nvidia-smi、tmux 或 nohup 加 setsid，Python 3.10+、NumPy 1.22+。保留原项目版 SGLang 0.5.19、PyTorch、Triton 和 Transformers。不可用 Python -O。运行盘需支持文件锁与硬链接，首次启动检查剩余空间大于 12 GiB，建议预留 25 GiB 以上。端口 48542/48543、48690/48691 应空闲。避免同时跑其他 GPU 作业。
- 一台双普通 RTX 4090 的机器，两张卡独立 TP1、batch 1。保留原 UUID 顺序，不要对整个任务设仅一张卡可见。迁移到不同的一对卡时须已有完整同版本部署，显式设 NEW_HOST=1。设备检查、MTP 核验、双卡资格检查和逐 token 校验仍会执行。仅有公共仓库或模型权重不足以复原私有引擎。
- 默认保留原捕图方式。原机器若出现 GCC 9 编译失败，可在启动前指定已安装且兼容的 CC、CXX、CUDAHOSTCXX。若已知分段捕图显存不足，预先设置 GDN_COMPACT=1 只捕获本次分段策略能访问的单步草稿片段，保留全部特征图、原生 Fixed、在线选长和验证/延伸宽度 2–16。此选项要求 v3_segments.py 源码模式匹配。改变捕图或编译设置须新建批次。

### 路径与离线输入

| 变量 | 读取内容 |
|---|---|
| PREVIOUS | 默认 RUNS/gdn_p1_p2_20261223_1846_r2。需有 manifest.private.json、ops/origin、deploy/P2/{9B,4B} 下的 src、execute.sh、frozen.json、plans/formal0.json、预热输入及每卡 Triton 缓存，另需 repo/results/gdn_ablation384_20261223_1607/data 的权重校验文件 |
| CT_ORIGIN、AB4_PY | 从 PREVIOUS/ops/origin 和原 base.sh 定位。使用原虚拟环境解释器路径，勿解析 Python 符号链接到系统解释器 |
| P2_DIR | gdn_tau40_p1p2_20261224_1040 下的同名 _P2 子目录，含 private/messages.jsonl。自动识别嵌套或直接放在 RUNS 下的目录。需 320 个单元 |
| DATA_CACHE | P2_DIR 缺失时可改用含固定版本 question.jsonl、test.jsonl、HumanEval.jsonl.gz 的缓存。文件摘要见 data_cache.py。复原后仍核对题面和两模型首轮 token 摘要 |
| SPEED_DIR | 默认 RUNS/gdn_speed_tau40_holdout_20261225_121308。需要原 seal.json、selection.csv、private/inputs.json、private/selected.json |
| SPEED_ROOT | 无 SPEED_DIR 时，指向原始运行区。holdout.py 用归档的 808 条元数据或原 inventory、分词模板和 Parquet 恢复同一份题单。可用 HOLDOUT、INVENTORY、SPEED8_PARQUET、SPEED32_PARQUET、TOKENIZER_DIR、SPEED_DEPS 或 SPEED_TOKENS 指定已有本地副本。需通过题池摘要、文本或 token 摘要、条目位置与长度校验，不会另抽样。此路线按需使用 PyArrow、Jinja2、tokenizers |
| PAPER9、PAPER4 | SpecDec++ 分类头目录，各含 src/paper.py 和 selected.pt。优先手工指定，其次采用旧 SPEED_DIR/deploy/9B 和 4B，再回退到原 base.sh 中的 O 和 X4，分类头 SHA-256 必须匹配 |
| RUN | 从未使用过的绝对路径，不带尾斜杠，位于解压目录、原部署和输入目录外。默认在 RUNS 下按时间命名。请记录实际路径 |

全部变量若需覆盖，均在调用前 export。路径简单且不带空格最稳妥。默认不联网，不下载或分享权重、题面或 token。批次开始前固定私有副本和队列。包内公开依据取自 pytenter/GDN-KDA_quantization 的 d212a163265c71e4757d1772ff93dac642b896c9，另沿用原双卡 SPEED、TAU40 P1/P2 与 Window Pilot 的适配器。data 目录仅含正式题单的标识、长度或摘要、选深开发统计和题池出处。partition.json 和 future.json 仅用于旧题池摘要核对，历史方案不作为本次统计方案。

## 已冻结的实验设计

| 每个模型各方法 | MT-Bench | GSM8K | HumanEval | SPEED 8K | SPEED 32K |
|---|---:|---:|---:|---:|---:|
| 题目或对话 | 64 | 128 | 128 | 32 | 32 |
| 请求 | 128 | 128 | 128 | 32 | 32 |
| 输出上限 | 1,024 | 1,024 | 1,024 | 4,096 | 4,096 |
| 9B 的 Best Fixed | 3 | 5 | 8 | 5 | 4 |
| 4B 的 Best Fixed | 3 | 5 | 7 | 5 | 5 |
| 综合倍率权重 | 1/4 | 1/4 | 1/4 | 1/8 | 1/8 |

- 阶段 short 6,912 条，阶段 speed 1,152 条，共 8,064 条。每张卡 short 3,456、speed 576。两卡各测每一档的一半，卡内依次完成两种模型，模型内先 AR 后投机。每个输入的八个投机方法相邻执行，方法位置在卡、模型和任务内平衡，含补充组。资格与预热独立。MT 第二轮一律取相同卡和模型当轮 AR 的第一轮回答。Causal greedy 条件下检查完整输出 token、停止原因和输入摘要。
- 模型为 Qwen3.5-9B/4B，FP32 GDN 递归状态、完整 BF16 KV、ReplaySSM 32 槽、CUDA Graph，目标验证和草稿延伸各 32 路 Split-KV，NEXTN top-1 单链，最大草稿长度 15，seed 1，温度 0，关闭思考，自然 EOS。AR 用原项目 aligned2 路径。主表不含量化、稀疏草稿、树形解码或其他消融。
- 前五行是 AR、开发集选择的原生 Fixed、Draft & Verify、SpecDec++、SVIP。后三行是 OWO、BanditSpec-15、TAU40。论文基线是原生 MTP 上的控制规则适配。TAU40 采用 linearTau11 的 F1b、统一一步前瞻和 τ=0.40。OWO 每请求以 2、5 启动，在最近 8 轮拟合成本，接受概率上限 0.98。
- 附表沿用同批 Fixed、B15、TAU40，增加 B4 一行。两种 UCBSpec 共用 Policy，奖励为 (accepted+1)/实际轮秒数，启动后每次只使用已完成的反馈。置信参数 0.05，探索项的尺度和对数内乘数保持 15。B15 和 B4 的候选集分别为 1–15 和 1–4，各自升序探索一遍。此对照同时反映候选范围和启动探索长度。不能据此单独归因于某一个因素。
- 每个请求、方法、模型计时一次。此次复用已曝光的原 P2 与 SPEED 高熵 open_books，所有正式计时和输出均重新生成。绝对速度按总 token 数除以总秒数。解码剔除首包，端到端含预填充。倍率先同卡按总量计算，再取两卡几何平均，因此可能与直接相除的表格绝对速度不同。
- 配对 Bootstrap 50,000 次，随机种子以 446 为基准，按任务和 GPU 分层，MT 再按类别、SPEED 再按长度四分位分层，同题各法用同一组抽样次数，MT 两轮绑定。主比较预设为两种模型五列中 TAU40 对 Fixed 的解码增益，分别给出 Bonferroni 校正的 99.5% 区间。所有其他 95% 区间作描述。单遍计时的题间重采样不涵盖全部硬件时序漂移。

## 监控、故障和交付

```bash
python3 -B status.py "$RUN"
tail -n 40 "$RUN.driver.log"
```

首次启动先自检和封存两阶段，再后台启动。每阶段单独校验权重、双卡资格与图路径。总进度看 status.json，具体日志在 short/ops 与 speed/ops。ETA 只估算当前阶段。暂时性工作进程故障最多自动重试两次。原始输出与同卡 AR 不一致即保留 divergence.json，拒绝续跑。部分回执续跑前检查连续性、协议、轮次、输入和历史。完成阶段通过摘要与计数复核后跳过。不要用清空回执、改校验文件或重拼批次来消除错误。

`DONE.json` 中 verified 为 true 后，再用原环境运行 `"$AB4_PY" -B score.py "$RUN"`。归档 GDN_Formal_4090_Results.zip 提供以下文件，在解压后的结果目录执行 `python3 -B recompute.py` 可用 Python 和 NumPy 独立复算，不需要模型。

| 文件 | 作用 |
|---|---|
| REPORT.md、paper.tex | 两模型的解码与端到端主表和附表、配对比较、探索统计。独立 LaTeX 文档共四页 |
| TAU40_Main_Eight.tex、TAU40_Bandit_Fairness.tex | 论文解码主表、动作范围补充表，各文件包含 9B 和 4B，两者可分别编译或嵌入 |
| main_decode_*.tex、supp_decode_*.tex、main_e2e_*.tex、supp_e2e_*.tex | 单表片段，主稿加载 booktabs 和 graphicx |
| rates.csv、macro.csv、per_gpu.csv | 分列绝对值、综合倍率、分卡方向 |
| comparisons.csv、vs_fixed.csv、bandit.csv、depth.csv | TAU40 对各组的配对收益、对 Fixed 的收益、B4 对 B15、选择深度和探索开销 |
| requests.csv、jobs.csv、两阶段的压缩追踪及复算脚本 | 脱敏计时、逐包时间、逐轮动作和历史反馈。可独立核对排程与统计。原始 token 完全一致性由服务器私有审计负责 |

在论文导言区加载 booktabs 和 graphicx，正文主表使用以下代码。补充表可放附录。原有六行表保留为历史版本，不在同一稿中重复插入。

```tex
\def\TAUinline{}
\input{TAU40_Main_Eight.tex}
% Appendix
\input{TAU40_Bandit_Fairness.tex}
```
