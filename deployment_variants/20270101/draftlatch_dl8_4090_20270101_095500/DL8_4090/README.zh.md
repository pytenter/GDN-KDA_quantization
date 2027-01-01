# DraftLatch · RoleBench 与 Arena-Hard 双卡八方法实验

主问题是 DraftLatch 相对按开发集选择深度的 Best Fixed，有多少单请求解码吞吐变化。两个任务分别比较 Qwen3.5-9B 和 4B。所有结果由本批实测产生。运行后首先看 `RUN/share/REPORT.zh.md`。

## 如何运行

本包沿用本地 Bench4090 的私有 r2 部署。提供完整队列、原生接入补丁、输入清单、双卡启动、回执和轨迹核验、选深、统计、复算、结果打包及 CPU 自检。**权重、原私有推理引擎、冻结参数和 Python 环境由已完成上一轮测试的机器提供。** 新机器仅安装公开版 SGLang 无法替代这些资产。解压后在 Linux 下进入 DL8_4090，避免在原部署或上一轮目录内解压。

使用上一轮在本地实际执行成功的可信 Bash 配置。将下方两个绝对路径替换成实际值。父目录须已存在且可写，位于包外和旧实验之外。新配置仅提取路径，旧 RUN 只用于校验消息，绝不读取旧计时作为新结果。

```bash
set -euo pipefail
umask 077
sha256sum --quiet -c SHA256SUMS
OLD=/absolute/trusted/previous/site.env
PARENT=/absolute/experiments/run
CFG=$(bash from_previous.sh "$OLD" "$PARENT")
BASE=$(dirname "$CFG")
echo "$CFG"
bash run_all.sh "$CFG" 2>&1 | tee -a "$BASE/run.log"
```

使用 tmux 等持久会话。保存打印的 CFG 路径。**中断时使用同一个 CFG 再执行最后一行**，同时将 BASE 赋为该 CFG 的父目录。不要重新运行 from_previous.sh，后者每次新建目录。若旧配置的 RUN 地址已过期，可在启动前将新配置的 PREV_BENCH 明确设为上一轮含 private/messages.jsonl 的实际输出根目录。配置是 shell 文件，仅使用本人已核实可信的配置。不要把密钥或模型内容贴入对话。

没有旧配置时，把 site.env.example 复制到包外，手动填入以下绝对路径，权限设为 600，直接把它作为 CFG。

- RUN 指向专用空目录或尚未创建的新目录。PREVIOUS 指向原 gdn_p1_p2_20261223_1846_r2，其下应有 manifest.private.json、deploy/P2/{9B,4B} 和 repo/results/gdn_ablation384_20261223_1607/data。该目录只读。
- CT_ORIGIN/base.sh 给出 PY、V 和 4B 的 M。9B 位于 V/models/Qwen3.5-9B，V/src/env_gpu.sh 和两模型权重摘要必须可用。SCORE_PY 指向同一 PY，使用原 Python 3.10+、NumPy、Torch、Transformers、Triton、SGLang 0.5.19。PAPER9、PAPER4 均含原 src/paper.py 和 selected.pt。
- 需要两张空闲的普通 RTX 4090 24 GiB，启动前至少 24 GiB 可用磁盘空间。使用物理 UUID 隔离各卡。默认端口 50110、50111、50120、50121，若已占用，启动前在新配置里更改 DL_PORT。不会杀掉已有任务。持续占卡时等待 30 分钟后退出，可在空闲后原配置续跑。
- 输入优先级依次为 PREV_BENCH/private/messages.jsonl、BENCH_INPUTS 下的 pilot.jsonl 与 holdout.jsonl、按 panel/sources.json 固定版本下载的两个公开 JSONL。前两者均兼容上一轮含 LongFact 的文件，只读入 RB/AH，不用旧输出或旧计时。选择其中一个有效来源即可。离线准备可运行 `python3 -B panel/prepare.py --cache /absolute/new/cache --out /absolute/new/inputs`。按 manifest.csv 核对 240 条 ID、原始消息摘要和分组。官方模板处理后两条已知 RB 留题输入相同，严格检查其原始摘要、差一个空白字符、模板文本与 token 序列完全相同，其余重复输入均会报错。

## 队列和比较

| 阶段 | 每卡设计 | 两卡合计 |
|---|---|---:|
| 00_qual | 4 个自建探针 × (AR + 15 个固定深度 + 6 种自适应方法)，最多 128 枚 | 176 |
| 01_dev | 2 任务 × 40 题 × (AR + 15 个固定深度) | 2,560 |
| 02_holdout | 2 任务 × 80 题 × 8 方法 | 2,560 |

共 5,120 条正式生成，另有资格与非计时预热。9B 和 4B 各有 2,560 条正式请求。每阶段两卡并行，跨阶段等待两卡都通过核验。只允许在新输出目录工作。原始回执按请求落盘，任何分歧必须保留并处理。资格阶段检查所有深度与六个自适应方法的执行、图和动作路径，要求同时有自然停止与达到上限。

- GPU 0 固定 9B，GPU 1 固定 4B，各自 TP1、batch 1、greedy、关闭思考、自然 EOS，开发和留题上限均为 1,024。原生 NEXTN 单链，完整词表，GDN 状态 FP32，完整 BF16 KV，ReplaySSM 32 槽，目标与草稿扩展均 32 路 Split-KV，保留 CUDA Graph。没有 h32、双流、稀疏注意力或重新训练。
- RoleBench 为英文 role-generalization 的 role_specific 测试，10 个角色各 4 开发题和 8 留题。Arena-Hard v2.0 只用 creative_writing，40 开发题和 80 留题。均为固定单轮消息，继承种子 446。测试自定义吞吐，不测答案质量。
- 每个模型和任务分别在原初筛题上，按总解码 token 数除以总解码秒数选择最快 k∈{1,…,15}，全精度并列取小者。两卡开发阶段审计完再写 dev_grid.csv 和 selection.json，随后才生成留题队列。续跑将从原始开发回执重算，深度或摘要变化会停止。没有留题 oracle。之前已查看过这两项任务上的其他方法结果，因此这是任务筛选后的补充比较。
- 留题八法为 Aligned AR、Best Fixed、Draft & Verify、SpecDec++、SVIP、OWO、BanditSpec-15、DraftLatch。五个待补项沿用原工程的 fixedk、dv、specpp、owo、ucbspec 实现。SVIP 用冻结 speed8 组，DraftLatch 用 single104 与 τ=0.40。每题先在独立 AR 图配置下获得本轮参考，投机方法在同一批投机引擎中按题交错。每个任务中各对方法的先后次序各占一半，不同 GPU 顺序相反。逐题核对所有方法的输入、输出 token 和停止状态，逐轮复核固定深度、动态轨迹及 OWO 与 BanditSpec 的反馈。
- 解码不含首包及其等待，端到端含预填充。先算各任务总量速率，再算 100 × (DraftLatch 吞吐 ÷ 对照吞吐 − 1)。每模型对两任务的比值等权取几何平均。每题各方法只跑一次。50,000 次配对 bootstrap，RB 在角色内抽题，AH 按题抽样。四项相对 Best Fixed 的主要解码比较另报 98.75% Bonferroni 区间，整体置信水平 95%。RB 将两条相同渲染输入绑定后另行复核。区间不覆盖选任务、选深和重复计时的波动。

## 工具与结果

使用原 Python 执行 `PYTHON=/absolute/old/python bash launch.sh check`，仅测试 CPU 调度、控制器轨迹、错误拒绝和统计。以下子命令可按需使用。正常情况只需 run_all.sh。请勿在运行时修改包、私有依赖或结果文件。

```bash
bash launch.sh inputs "$CFG"
bash launch.sh prepare "$CFG"
bash launch.sh dev "$CFG"
bash launch.sh status "$RUN"
bash run_all.sh "$CFG"
```

status 需要实际 RUN 的绝对路径。dev 可选，只用于尚未建队列的运行，完成后用 run_all.sh 接续。若日志提示已封存内容变化，保留原目录、先排查原因。修正路径、私有引擎或协议后应启用新 RUN，不能混用计时。

- RUN/selection.json 与 dev_grid.csv 保存四个选深与全部 60 个开发单元。各阶段 audited.json、QUEUE_AUDITED.json 和 ANALYZED.json 记录验收状态。logs 下有每卡每阶段引擎日志、约每 4 秒一次的遥测。不可把日志或原始响应直接发到外部。
- share/REPORT.zh.md 给出四项主要对比和每模型的双任务均值。rates.csv 有完整 32 个留题单元，effects.csv 覆盖各对照的解码与端到端增益，ordering.csv 展示顺序分组和胜负，rb_cluster.csv 为重复输入敏感性分析，timings.csv 为 5,120 条脱敏计时，protocol.json 与 telemetry.json 为配置及环境摘要。
- run_all.sh 完成后会重新读取原始回执和逐轮轨迹，独立复算计时、深度、主区间，再生成本机 DL8_4090_Results.zip 及其 SHA-256。该包采用文件白名单，不含原题、模型输出、私有配置、原始日志或 GPU UUID。解压到空目录后在该目录执行 `python3 -B verify.py .` 可独立复核统计，依赖 NumPy。完整逐 token 检查只能在原机进行。
- 核查遥测异常和频率后再判断速度差。设备采样无法排除短暂干扰。两模型各绑定一张卡，避免用跨卡差异推断模型规模效应。不要把本批计时和 RTX 4090 D 主表当成同批结果。

## 源码依据

沿用实验仓库 pytenter/GDN-KDA_quantization 的 77662aff0bf094367d854c204f595cb9e94d5411 内 Bench4090，含原先已修正的 RB 输入校验。按 20261225 GDN_Formal_4090 的原生策略和轨迹校验恢复五项方法，选深口径与 results/draftlatch_single104_20261229_2330/recompute.py 一致。仅原机执行真实资格检查后才可判断私有部署是否兼容。
