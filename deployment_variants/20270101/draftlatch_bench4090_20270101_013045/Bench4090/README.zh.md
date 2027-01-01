# DraftLatch 和 SVIP 的三组独立单请求测试

沿用 DraftLatch_BenchPilot 的完整题单。初筛与留题在任何新测速之前已冻结。每项都进入复测，不按初筛输赢删题。最终看 02_holdout 的每任务解码吞吐增益。两张本地普通 RTX 4090 分别固定运行 Qwen3.5-9B 与 Qwen3.5-4B。初筛与复测分别统计，补充结果与原主表分开。

## 启动

本包是用户原有私有 r2 运行环境的增量包。已包含抽题程序、来源版本、清单、控制器、引擎接入、队列、审计、统计和复核。需要原机的模型、r2 部署、私有 SGLang、初始化资产和 Python，通用 SGLang 环境无法直接复现这套实验。只在包外新建运行目录，不会安装环境、修改原始部署或提交仓库。

1. 在 Linux 上解压并进入 Bench4090。确认两块卡与给定 CUDA 可见范围匹配。用前次本地 single104 或 OLS 运行的配置查找 site.env.example 中的真实路径，把模板复制到包外并填好，权限设为 600。RUN 必须是全新目录。不要将带有原 RUN 的旧配置直接传入。
2. 检查同机旧 r2 使用的 Python 3.10+、NumPy、PyTorch、Triton、Transformers 与 SGLang 0.5.19，SCORE_PY 指向该 Python。约定 PREVIOUS 下有 manifest.private.json、deploy/P2/{9B,4B}/、repo/results/gdn_ablation384_20261223_1607/data/。CT_ORIGIN/base.sh 提供 PY、V 和 4B 的 M。9B 默认位于 V/models/Qwen3.5-9B，两卡共用 V/src/env_gpu.sh。PAPER9、PAPER4 各包含 src/paper.py 和 selected.pt，私有 r2 在建图时读取并校验它们；无 SpecDec++ 测速任务。默认端口 49910、49911、49920、49921，可调整 DL_PORT。预留约 24 GiB 可用磁盘空间和两张空闲的普通 4090。脚本核对物理 UUID，等待已有计算任务结束。
3. 在持久会话中执行下列命令。用实际私有路径替换例子，一键入口在启动时自动准备输入并用原部署的副本建图。中断后用同一命令恢复，完整审计后重入只复算。

```bash
umask 077
set -euo pipefail
CFG=/private/config/bench4090.env
bash run_all.sh "$CFG" 2>&1 | tee -a /private/logs/bench4090.log
```

运行时可从另一终端进入包目录，用 `bash launch.sh status /实际/RUN` 查看进度。进度只用已经有三条同题回执的记录，未完成阶段显示的速率仅作参考。两卡独立进程并行，阶段间等待对方完成审计。每阶段先跑本卡 AR，再在同一个投机进程内成对交替 SVIP 和 DraftLatch。AR 使用不同建图配置，不能与投机方法在同一引擎内任意轮换。每个分组中两种投机方法各有一半题先运行，两卡同题顺序相反。预热不出现在测速表中。

## 固定题单与来源

| 代码 | 单轮任务 | 初筛 | 留题 | 使用方式 |
|---|---|---:|---:|---|
| RB | [RoleBench 英文角色泛化](https://github.com/rolellm/RoleBench) | 40 | 80 | role_generalization 对应的 role-generalization/role_specific/test.jsonl，10 个角色各 4 和 8 题。以 Respond in character as {role}. 作自定义系统消息，user 使用原始 question。 |
| LF | [LongFact-Concepts](https://github.com/google-deepmind/long-form-factuality/tree/main/longfact) | 38 | 76 | 38 个主题各 1 和 2 道原始概念题，使用 prompt。 |
| AH | [Arena-Hard v2.0 Creative Writing](https://github.com/Arena-OSS/arena-hard-auto) | 40 | 80 | 仅从 250 条 creative_writing 中抽取，保留原语言与 prompt。 |

这三组报告的是自定义解码吞吐测试，未测量原 benchmark 的质量分数，不调用外部裁判。panel/sources.json 固定原始提交，manifest.csv 固定行号、ID、分组和 UTF-8 消息摘要，种子 446。两阶段无重复消息。角色设定仅用于生成文本，所有输入只作为模型数据，不执行返回代码或工具请求。遵守来源数据的使用条款，题目、输出及私有工作区保留在本地。

首次运行只从 raw.githubusercontent.com 获取固定的 40 个公开 JSONL 文件，模型不联网。若已有上一轮抽题包导出的完整输入，直接设置 BENCH_INPUTS。也可在能访问 GitHub 的机器运行以下命令，将结果目录移到本地，并在配置中填写 BENCH_INPUTS。请勿将缓存或结果写进旧实验或本包。

```bash
python3 -B panel/prepare.py --cache /private/data/sources --out /private/data/bench_inputs --split both
```

## 独立命令

- `bash launch.sh check` 只做 CPU 自检，需 NumPy，可用 PYTHON 指定解释器。
- `bash launch.sh inputs "$CFG"` 获取或核验 354 条消息，不使用 GPU。
- `bash launch.sh prepare "$CFG"` 校验源码、权重、分词及配置，在 RUN 中制作隔离部署，尚未启动推理。
- `bash launch.sh run "$CFG"` 从头完成两阶段并输出分析。若只想先检查初筛，可改用 `bash launch.sh pilot "$CFG"`，之后用 resume 继续。
- `bash launch.sh resume "$CFG"` 重新核验并接续同一任务。会核验已完成回执并跳过完整请求。已经写入的分歧记录将阻止把该轮当作正常数据。按题保存进度，未完成的请求可能需要重做。
- `bash launch.sh score "$CFG"` 在全阶段完成后重读原始回执和逐轮轨迹，复算并对照原结果，不调用 GPU。
- `python3 -B verify.py "$OUT"` 用独立代码复算全部点估计，OUT 指向 RUN。最后执行 `(cd "$OUT/share" && sha256sum -c SHA256SUMS)`。

## 实验协议

- GPU 0 跑 9B，GPU 1 跑 4B。TP1、batch 1、greedy、关闭思考，最多输出 1,024 枚，允许 EOS。AR 使用同一数值对齐设置。投机采用 NEXTN 原生 MTP 单链，K=15，完整 BF16 KV、FP32 GDN、ReplaySSM 32 槽，目标和草稿扩展均采用 32 路 Split-KV，保留 CUDA Graph。
- DraftLatch 采用正式 single104 原始 m+2 列，τ=0.40，两个模型共享 104 个参数。SVIP 采用原冻结的 svip-tuned，使用与原短任务相同的 speed8 配置组。实际阈值保存在 share/protocol.json。没有针对新增题调参，无小词表、双流、稀疏注意力、强制长度或带额外探针的正式计时。
- 00_qual 使用 4 条自建探针，每模型每方法各一次，共 24 条，最多 128 枚，要求同时覆盖 EOS 和达到上限。01_pilot 共 708 条生成，02_holdout 共 1,416 条。合计 2,124 条测速加 24 条资格，不含预热。每题每模型每方法一次。
- 按题对齐输入、完整输出、停止状态，校验 CUDA Graph 路径、k、动作、接受与交付、时间及设备身份。遇到不一致时保留 divergence 记录、停下相应计时并查明原因。不跳过失败题目，不允许更换慢题。现场变化需重新建 RUN，不能混入旧数据。
- 每个模型单独计算各任务总 tok/s。解码排除首包及其等待时间，端到端包括预填充。增益为 100 × (DraftLatch tok/s ÷ SVIP tok/s − 1)。三个任务等权的几何平均仅用作本次新增面板汇总。配对 bootstrap 50,000 次，RB 在各角色内部抽题，LF 对主题整组抽样，AH 按题抽样。每阶段另对 2 个模型 × 3 项解码比较给出 Bonferroni 校正区间。样本区间不涵盖同题重复测量误差。
- 初筛与留题各生成一份独立报告。主判断按留题 6 个分项给出正负结果和区间。不要仅依据某一档最快结果推断所有对话任务。首枚停止比例按 SVIP 的 k=1 交付轮统计，随输入变化的关联不等于因果。每轮时间用解码总时长除以交付轮数。
- 真实主机存在 GPU 频率变化和同步开销差异。logs/telemetry.jsonl 每约 4 秒记录负载，share/telemetry.json 汇总至复测审计时的异常、温度和频率。另用 ordering 查看先运行哪种方法对结果的影响。留意模型与物理卡绑定造成的混杂。

## 文件

主报告在 RUN/share/REPORT.zh.md。每阶段另有 effects.csv、mechanism.csv、pairs.csv、ordering.csv、early_stop.csv，文件名带 01_pilot 或 02_holdout 前缀。effects 中 GM 表示三任务几何平均，正值代表 DraftLatch 更快。每阶段的 95% 逐项区间和针对六个分任务解码比较调整过的 lower_family、upper_family 单独保存。pairs 只含 ID 和指标。初筛跑完即可读 RUN/share/01_pilot.md。最终检查 QUEUE_AUDITED.json、ANALYZED.json 和 verify.py 的通过提示。保留整个 RUN 以供复核。

本包已做 CPU 题单、双进程模拟回执、恢复、统计和伪造回执拒绝测试。实际 CUDA 与私有依赖由原机执行资格验证。无需将旧 R2、模型、私有回执或原始消息上传到任何地方。
