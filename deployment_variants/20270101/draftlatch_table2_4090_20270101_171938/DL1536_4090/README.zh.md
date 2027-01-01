# DraftLatch · Table 2 五项消融补测

本包用于已经完成 DL8_4090 实验的本地 Linux 双 RTX 4090 机器。GPU 0 专跑 Qwen3.5-9B，GPU 1 专跑 Qwen3.5-4B。各卡 TP=1、batch=1。同一阶段两卡并发执行，阶段间等待两卡都验收通过。每个正式输入运行一次 Aligned AR 和三种投机方法。

## 1. 计数和口径

| 工作负载 | 每模型的题目 | 每模型每方法请求 | 生成上限 | 四方法两模型请求 | 来源 |
|---|---:|---:|---:|---:|---|
| MT-Bench | 64 个两轮对话 | 128 | 1,024 | 1,024 | 复用 4090 D |
| GSM8K | 128 | 128 | 1,024 | 1,024 | 复用 4090 D |
| RoleBench | 80 | 80 | 1,024 | 640 | 新测 4090 |
| Arena-Hard v2.0 Creative Writing | 80 | 80 | 1,024 | 640 | 新测 4090 |
| SPEED-Bench 8K 高熵 open_books | 32 | 32 | 4,096 | 256 | 新测 4090 |

合计每个模型 448 次 AR 和 1,344 次投机，合并两模型 3,584 条。新增 1,536 条，包括 384 条同批 AR 和 1,152 条投机，每卡 768 条。四道自建探针共 32 条资格请求，另有引擎预热，均不计入正式统计。只用 8K 正式留题 ho-speed8-00 至 ho-speed8-31，不能用原 16 题开发集。data/speed8.csv 的 gpu 字段用于核验历史选题文件，实际卡号始终以 jobs.csv 为准。两组各 40 条的开发消息只用于核验输入清单。

- Static-5 用单目标预测器做四次真实预测与标量读回，结果丢弃，连续扩展到 5。不要换成无控制器的 Fixed-5。
- Stepwise 在 m=1…14 使用全历史的 m+1 原始列，严格大于 0.40 才继续，最短一枚。
- DraftLatch 在 m=1…13 使用原始 m+2 列，共 104 个权重和偏置。若不继续则再补一枚，m=14 直接补到 15。两模型使用同一个冻结头。Static-5 与 DraftLatch 共享 13 个已捕获的预测图，Stepwise 另有 14 个。
- 原生 NEXTN、完整词表、FP32 GDN、BF16 KV、ReplaySSM 32 槽、Split-KV 32、CUDA Graph、关闭 thinking、seed 1、自然 EOS、贪心。不会启动其他基线、训练或调参。先完成同批 AR，三种投机方法在同一投机引擎按题交错。按 RoleBench 角色、SPEED 长度四分位等分层，每对方法在各层先后各半，另一张卡反向。

## 2. 本机依赖

压缩包内有调度、接入补丁、原控制器、输入清单、历史子集、统计、复算及启动脚本。已有的私有部署负责模型推理。需要 Linux、Bash、coreutils、flock、setsid、nvidia-smi、两张独占的普通 RTX 4090、至少 24 GiB 可用磁盘，以及原项目 Python 3.10+、NumPy、项目版 SGLang 0.5.19、Torch、Triton、Transformers。离线 check 只需 Python、NumPy 和常用 Linux 工具。权重、原始题面、私有模型头和引擎未随包分发。

1. 使用上一轮 DL8 或 Bench4090 的可信私有 Bash 配置。它应能定位 PREVIOUS，即 gdn_p1_p2_20261223_1846_r2 原部署，以及 CT_ORIGIN/base.sh、V/src/env_gpu.sh、PAPER9、PAPER4、SCORE_PY。PAPER9 和 PAPER4 是旧引擎初始化与资格校验的依赖，正式队列不含 SpecDec++。
2. 短任务默认从前一批 RUN/private/messages.jsonl 只读复用。也可设 BENCH_INPUTS 指向含 pilot.jsonl 和 holdout.jsonl 的原目录。两者都未设置时才按 panel/sources.json 的固定版本读取两份公开数据并校验消息摘要。离线缓存可用 python3 -B panel/prepare.py --cache /绝对路径/缓存 --out /绝对路径/新输入目录 生成。保留 RB-00-0932 与 RB-00-2255 的已知前导空格差异。只允许该对官方模板渲染碰撞。
3. SPEED_DIR 应含原先的 seal.json、selection.csv 和 private/inputs.json，通常为 gdn_speed_tau40_holdout_20261225_121308。若只有 formal/speed 副本，需用已核验归档中的原始 seal 摘要设置 SPEED_SEAL_SHA。另一种已有资产是 DL20556 私有 deploy/9B/input-tokens.json 或等价 4B 文件，使用 SPEED_BANK 和先前已验证 engine.sha256 中对应的 SPEED_BANK_SHA。不得从待验文件临时生成信任摘要。只读取 32 个正式 8K 输入。公开计时 CSV 不含完整输入 token，无法代替。
4. 此包只在新目录复制并打补丁，校验原始在线引擎、冻结配置、模型、消息、输入长度和任务绑定。请先确认以前的 Bash 配置可信。放在旧运行目录、源仓库和本包之外的空闲位置。全部密钥和模型文件留在原机。

## 3. 启动

在 Linux 上解压后进入 DL1536_4090。把三个路径替换为已核实的绝对路径。父目录应已存在。首次运行才创建配置。

```bash
set -euo pipefail
umask 077
sha256sum --quiet -c SHA256SUMS
bash launch.sh check
OLD=/absolute/previous_DL8/site.env
PARENT=/absolute/private/runs
SPEED=/absolute/gdn_speed_tau40_holdout_20261225_121308
CFG=$(bash from_previous.sh "$OLD" "$PARENT" "$SPEED")
printf 'CFG=%s\n' "$CFG"
bash launch.sh prepare "$CFG"
bash start_bg.sh "$CFG"
```

也可将 site.env.example 复制到包外全新的私有目录中，填妥后设 CFG 指向它。手动选择 SPEED_BANK 时不要保留其他互相冲突的输入配置。请记下 CFG。prepare 完成资产验证、输入封存和补丁编译，不启动正式计时。start_bg.sh 返回 PID、日志与退出码文件路径，退出码 0 且所有验收通过才表示成功。前台执行可用 bash run_all.sh "$CFG" 代替后台命令，两者不要同时执行。

```bash
OUT=$(bash -c 'source "$1" >/dev/null; printf "%s" "$RUN"' cfg "$CFG")
bash launch.sh status "$OUT"
```

可选的 bash launch.sh qual "$CFG" 仅在首次正式启动前运行资格探针，之后启动 run_all.sh 会续用同批资格回执。完整驱动自动执行资格、短任务、8K、复读、统计与打包，无需先单独运行 qual。端口为 DL_PORT 加 0、1、10、11。默认 50320，首次封存前可改。

## 4. 中断及异常

- 一次只启动一个驱动。先核对 PID、原日志、子进程、设备和端口。中断后继续使用同一个 CFG 和原目录执行 bash start_bg.sh "$CFG"。若已完成 GPU 队列，驱动只重读审计和复算。也可仅执行 bash launch.sh score "$CFG"。不得清空旧回执、重新抽题或用另一批的时延替换本轮时延。
- 遇到共卡采样会记录 INTERFERENCE.json 并停止本批工作，不操作外部进程。发现该文件、逐 token 分歧、清单漂移或改动已封存的测量实现时，保留原始现场，调查后用独立目录重新进行可比的验证。驱动不会删掉慢题或负结果。约每四秒采样，短时争用可能漏检，人工核查峰值显存、温度、时钟和采样缺口。
- 若短任务和 8K 都缺输入，先恢复相应的可信原始归档。不要在缺少必要输入时让引擎猜题。禁止关闭断言、绕过哈希或虚构回执。

## 5. 统计与交付

同一 GPU、任务和方法内使用总量。纯解码吞吐为总输出扣首包 token 后除以扣首包后的时间，每轮交付和时间用各自总量除以有输出的轮数，Calls 是每千枚解码 token 的 DAP 调用数。端到端含预填充。先计算各卡内比值，再在任务内跨卡等权几何平均，最后对五项任务等权几何平均。MT 两轮组成一个抽样单位。GPU、任务、MT 类别、SPEED 四分位、RoleBench 角色内按题配对重采样 50,000 次，报告逐项百分位 95% 区间。主表保留两条等价渲染记录，敏感性分析按 79 簇重采样。

主对比依次是 Step / S5、DL / Step、DL / S5。DL / Step 同时改变预测目标、最短深度和停止策略，不能把差值全部写成最后一次读回的纯开销。不要把三组百分比直接相加。各任务和方法都需要保留，独立报告两批设备和选择过程。新结果只用于更新 Table 2 与对应消融段落。旧表的 12.11%、10.83%、0.27%、1.30%、13.68%、13.36%、7.51%、8.79% 不能直接沿用。

| RUN 下的路径 | 功能 |
|---|---|
| QUEUE_AUDITED.json、ANALYZED.json | GPU 回执审计与离线统计完成标记 |
| share/REPORT.zh.md、share/table2.tex、share/table2.csv | 中文结论、LaTeX 候选、六行完整数值 |
| share/by_workload.csv、share/by_gpu.csv | 逐项增益、区间及同卡绝对量 |
| share/sensitivity.csv、share/cross_run.csv | 合簇、分硬件、逐项剔除、与旧轨迹计数的差异 |
| share/timings.csv、share/reuse.csv | 分开的 1,536 条新记录及 2,048 条历史记录 |
| share/telemetry.json、share/protocol.json | 去标识的设备监控和口径 |
| DL1536_Results.zip、DL1536_Results.zip.sha256 | 仅白名单导出，含复算代码 |

解压结果包到新的空目录后进入 DL1536_Results，执行 sha256sum --quiet -c SHA256SUMS 和 python3 -B verify.py。复算器检查固定清单、配对、轨迹计数、逐卡总量和重采样结果。逐 token 和逐轮原始证据仅在私有运行目录核查。跨批计数比较只能发现部分差异。

## 6. 来源

实验仓库 pytenter/GDN-KDA_quantization，提交 6fe1c592c1f0d818a27785cbf8de667ad20ca786。控制器与 DL20556 相同，双卡启动、引擎补丁和输入验证基于该提交的 deployment_variants/20270101/draftlatch_dl8_4090_20270101_095500。历史复用文件从 results/draftlatch_single104_20261229_2330/requests.csv 中筛选 02_eval 的 MT 和 GSM 四种方法，原文件 SHA-256 为 9c2918afe3afd554e7dae4ef3187dff5c62d561817d4585272c5caea18adb28a。reference.csv 仅含原 8K 及 DL8 两项留题的 DraftLatch 计数，无历史计时。论文基于 pytenter/icml2027 的 65eb5b5ccef9b2e5244bfbffe818c0bb451cde44。
