# GDN 任务质量实验 · 本地双 RTX 4090 · 每题最多生成 2,048 个新 token

基于 [P0-C 已验收部署](https://github.com/pytenter/GDN-KDA_quantization/tree/7627b313068bf1ca9ef1d60461238eaf2c0cf191/deployment_variants/20261226/gdn_p0c_hibana_20261226_1132) 的独立增量包。需要原服务器私有部署、模型和虚拟环境。旧版的 1,024 token 结果保持原样，不能合并或作为本轮断点。每张卡独立运行一个模型，单请求 TP=1、batch=1。

| 物理显卡 | 模型 | GSM8K | HumanEval | 正式生成 | 资格生成 |
|---|---|---:|---:|---:|---:|
| GPU 0 | Qwen3.5-9B | 1,319 × 4 | 164 × 4 | 5,932 | 8 |
| GPU 1 | Qwen3.5-4B | 1,319 × 4 | 164 × 4 | 5,932 | 8 |

## 复用私有环境

在已完成 P0-C 的 Linux 主机解压。用该次记录中的实际路径设置下列环境变量，均为绝对路径。不要修改旧目录。只在本地服务器运行生成阶段。

| 变量 | 说明 |
|---|---|
| P0C | 旧的本地私有 RUN，含 DONE.json、protocol.json、deploy/9B、deploy/4B、两模型历史 short 回执和计划，不能指向公开结果 |
| PREVIOUS | 当时私有 r2 路径，含 repo/results/gdn_ablation384_20261223_1607/data 下的模型权重校验单 |
| CT_ORIGIN | P0-C 使用的 base.sh 所在目录 |
| RUN | 位于上述目录和解压目录之外的全新实验路径，首次启动前不要创建 |
| QUALITY_PYTHON | 协调、统计与评分 Python，推荐 3.11 和 NumPy 2.3.5，默认 python3 |
| QUALITY_BASE_PORT | 默认 49721。GPU 0 使用 49721 和 49731，GPU 1 使用 49822 和 49832。首次启动前可换基准端口 |
| QUALITY_RUNTIME | 本机 docker 或 podman，默认 docker |
| QUALITY_IMAGE | 受信任的本地 Python 镜像，默认 python:3.11-slim。实际评分固定镜像 ID |

从原任务恢复 CC、CXX、CUDAHOSTCXX 等必要编译变量。虚拟环境和模型由原 base.sh 确定。进入解压后的包目录执行下列命令。两个子任务会自动并发启动。保持持久终端或使用 tmux。不要先创建 RUN，外部日志用同级文件。

```bash
set -euo pipefail
umask 077
export P0C PREVIOUS CT_ORIGIN RUN
sha256sum --quiet -c CHECKSUMS.sha256
python3 -B selftest.py --engine "$P0C/deploy/9B/src/online3.py"
python3 -B selftest.py --engine "$P0C/deploy/4B/src/online3.py"
bash quality.sh >"$RUN.driver.log" 2>&1
```

可先用 bash quality.sh --probe-only，只运行设备检查和两模型的资格阶段。通过后执行 bash quality.sh --resume 续跑正式题。也可使用默认的一次性入口。自检在临时目录使用合成记录，绝不产生正式成绩。

## 设备、内存和恢复

- 两卡各自持有 GPU 文件锁、物理 UUID、工作目录、编译缓存、端口与设备回执。进入框架时每个进程只看见一张卡，逻辑 cuda:0 对应其绑定的 UUID。GPU 0 的物理身份还与原 P0-C 校验。4B 的历史 MTP 校验值取自同模型已核验的原 GPU 0 回执，当前运行身份独立绑定 GPU 1。
- 在生成前和每个阶段入口读取设备状态。连续三次满足使用条件才启动。GPU 0 需无计算进程且空闲至少 23,000 MiB。GPU 1 需空闲至少 16,384 MiB，允许已有的一个低负载进程继续运行，其用量最多 1,024 MiB。两卡入口利用率均不超过 5%。检查 PID 和可读取的进程启动时刻。不会结束、暂停或重置已有进程。新增计算进程或负载升高时，在入口等待约一小时后仍不满足则只退出受影响的分支。检查无法预留显存，外部进程在生成期间仍可能改变占用。
- 两卡均用 8,192 的上下文容量和 8,224 的 KV token 池上限，替代原长上下文部署的分配。每题验证实际输入长度加 2,048 和 32 个预留位置不超过容量。只限制预热长输入，不裁切正式题。阶段内检查实际 CUDA Graph、状态、宽度、KV 与设备。原 9B 峰值接近整卡容量，能否稳定运行以本次资格实测为准。
- 使用 python3 -B status.py "$RUN" 查询进度。每张卡的入口日志在 RUN/logs/9B.log 或 4B.log。分阶段日志、检查记录和原始输出在 RUN/lanes/模型名/ 下。统一入口等待另一张卡完成，即使其中一张失败。出现分叉会保存证据，禁止跳过。
- 断线先确认原协调器、两卡任务与文件锁状态。原协调器仍在时不要重复提交。完全退出后运行 bash quality.sh --resume。若仅 4B 需要恢复可用 bash quality.sh --resume --only 4B，9B 同理。已核验模型通过摘要检查后复用。仅在同一协议、程序、设备、题单和输出上限下恢复。不能混入单卡旧包或更改过的计时。两边均完成才能合并。
- bash quality.sh --audit 在原机重新读回私有生成回执并合并，不启动模型。--no-score 允许先完成生成。--score-only 只读合并后的输出做评分，不加载 CUDA。

## 任务与评分

A0 保留原单位置 AR 计算路径，A1 启用 aligned2。均保留 ReplaySSM 32 槽引擎。允许 A0 与 A1 结果不同，比较逐题得失。Best Fixed 和 TAU40 真实生成，在原服务器与同模型同卡 A1 核对完整 token、输入、长度和停止记录，全部 5,932 次投机生成须被检查。相同题目输出文本一致时共享确定性测试评分。

固定深度为 GSM8K 两模型均 5，HumanEval 9B 为 8、4B 为 7。TAU40 沿用 F1b、τ=0.40、提前锁定、一步延伸。原生 NEXTN、完整历史、BF16 权重和 KV、FP32 GDN、关闭思考、严格贪心、seed 1、自然 EOS。1,024 改为 2,048 是最大新生成长度的变化，输出可提前结束。分数分母包含全部触顶和格式失败题。既有短题已曝光，按全量复测报告。耗时只作同模型同卡诊断。

GSM8K 按原题生成。使用显式 boxed 或 #### 答案，缺失时取最后数值，精确有理数比较。HumanEval 采用 P0-C 完整函数聊天提示。取首个匹配的 Python 或无语言代码块，否则用整段回复。原题测试和 check(entry_point) 生成 HumanEval chat pass@1。无补答或人工修补。

HumanEval 在独立的一次性 CPU 容器里执行。禁网、无宿主路径挂载、只读根目录、非 root、限制进程、内存和时间。先检查全部 164 个官方参考解。容器缺失或自检失败时保留生成结果，不能改用宿主执行模型代码。GPU 生成无需容器。可用独立临时目录预检，或在生成结束后按需执行以下命令。

```bash
python3 -B score.py "$PRIVATE_TEST_DIR" --check-sandbox
python3 -B score.py "$RUN" --gsm-only
bash quality.sh --score-only
```

若原机缺容器，只在已有授权的个人协调工作区和服务器之间经原有私有通道复制根目录 GENERATION_OK.json、private/predictions.jsonl，核验摘要并保留目录结构。使用同一份包、同一评分协议在合适的本机 CPU 容器继续评分。不要外发私有预测、登录配置、原始 token、权重或设备 UUID。遇到评分阻塞，保留 GSM8K 结果并明确标记 HumanEval 待评分。

## 交付与复算

根目录 GENERATION_OK.json 表示 11,864 次生成均通过合并核对。两项评分均通过后生成 QUALITY_DONE.json 及 Quality_Dual2048_Results.zip。结果包含脱敏 scores.csv、summary.csv、paired.csv、REPORT.md、paper.tex、metadata.json、recompute.py 和摘要清单。解压进入结果目录，执行 python3 -B recompute.py 和 pdflatex -interaction=nonstopmode -halt-on-error paper.tex。PDF 单列，避免改变归档摘要。

A1−A0 按题配对重采样 50,000 次，单位为百分点。另报双侧精确 McNemar 检验。单项区间没有做多重校正。零错配时零宽经验区间不能证明总体等价。公开复算重建汇总与区间，无法仅用公开摘要取代原始 token 核验与隔离测试。

## 数据和许可

- [GSM8K test.jsonl](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl)，原许可见 data/LICENSE-GSM8K。
- [HumanEval.jsonl.gz](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz)，原许可见 data/LICENSE-HumanEval。
- 运行前检查源数据哈希，对两模型各 256 条既有短任务核对输入指纹。答案、参考实现和测试均不进入模型输入。
