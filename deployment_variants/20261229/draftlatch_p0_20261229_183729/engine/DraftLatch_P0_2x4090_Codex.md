# 交给服务器端 Codex 的执行任务

请在我授权的两张普通 RTX 4090 上，用随附的 DraftLatch_P0_2x4090.zip 一次性跑完 DraftLatch 三项 P0 补测。允许本次实验在后台无人值守。请实际执行环境定位、启动、监控、故障恢复、复核和交付，跟进至完成。若找到同一补测已在运行或已完整验收，先接管监控或复核原批次，避免重复启动。只在本机授权的私有空间操作，不向 GitHub、论文仓库或外部服务上传，不改旧运行目录。

## 先核对范围

在独立新目录解压，进入 DraftLatch_P0_2x4090，先读 README.md、AUDIT.zh.md、PROTOCOL.zh.md 和 plan.csv，执行包内校验。参考仓库 pytenter/GDN-KDA_quantization 的 8cee6eda。旧 P0-1 是打乱分配，FixedTarget5 是离线预测，P1 的 READ/LOCK 已测总开销。除同批必要参照外，勿重跑已经完成的扫描、基线或跨后端实验。

本批只用 Qwen3.5-9B/4B、SPEED-Bench 8K/32K、GDN FP32 + BF16 全 KV、ReplaySSM 32 槽、NEXTN 单链、τ=0.40、贪心和自然 EOS。保留目标验证与草稿延伸 32 路 Split-KV。两卡各自 TP1、batch 1，分题并行，单题所有方法在同一卡上。每阶段各卡先 9B 后 4B，使用程序锁定的执行顺序。不得切成两卡张量并行或按方法分卡。

1. 动态深度上限用 cap4、cap5、cap8、cap12、K15 和本批原生开发集 Fixed。输出尾部被接受草稿贡献和实际 tok/s，禁止截断旧直方图估算速度。
2. 预测头用 single104、raw2、eq7、rawU、K15 及 refit1/refit15。只用 9B 开发前缀拟合重训对，冻结后迁移到 4B。对照组与原论文冻结头分别解释，不用主测数据调参。
3. 成本用 k=3/5/8/12，LOCK、FEAT、DEVICE、READ 正反顺序各一次。核对候选链和输出，另做 profile 插桩。自然生成测 NoOLS 与 jointOLS、jointNo、joint1。合图仍有主机读回，不能宣称完全消除了同步。

## 定位原环境并一次启动

- 在服务器的授权实验盘定位 gdn_p1_p2_20261223_1846_r2/manifest.private.json，设其父目录为 RUNS 并核实 PREVIOUS、ops/origin、源文件、权重清单、base.sh 和原版项目 SGLang 0.5.19。显式检查 GPU 0、1 的型号、占用、显存、供电限制、驱动、可用端口和磁盘空间。两卡有其他任务则等待，勿杀进程。用原虚拟环境和已验证的编译器。如果默认 GCC 缺少 C++20 头，在开跑前选择机器上可用的原验证版本，完整记录 CC、CXX、CUDAHOSTCXX 等配置。
- 优先定位原正式主实验 gdn_formal_4090_20261225_135850 的 speed 私有输入。次选 gdn_speed_tau40_holdout_20261225_121308 或同版本本地冻结缓存。若旧目录不在 RUNS 下，按 README 设置 PANEL、SPEED_DIR、SPEED_ROOT、PREVIOUS、CT_ORIGIN 等绝对路径。仅核实了完整可信部署确已迁移时可设 NEW_HOST=1。
- 优先定位 gdn_tau40_pred_cost_20261225_091236 和 gdn_p01_gpu0_20261225_2247 的私有原始回执，必要时设置 P1_DIR、P01_DIR。两份原始训练轨迹均缺失时，让脚本自动补 32 个 9B AR 和 32 个 force15。不能拿 4B 训练或用固定五枚标签替代。若没有 r2 私有部署或可信原始输入，先定位同摘要备份，确实缺失时列出所缺原件和已检查的目录。禁止用普通 Transformers、模拟值或未经校验的替代题单冒充真实运行。
- 在同一 shell 中、确认 `RUNS` 后执行。若已有有效 RUN 不要重新赋值，按下文恢复。

```bash
set -euo pipefail
umask 077
: "${RUNS:?locate the original private runs directory first}"
export RUNS="$(realpath "$RUNS")"
sha256sum --quiet -c CHECKSUMS.sha256
bash launch.sh "$RUNS" --check
export RUN="$RUNS/draftlatch_p0_$(date +%Y%m%d_%H%M%S)"
bash launch.sh "$RUNS"
python3 -B status.py "$RUN"
```

记录真实 RUN 及环境变量到本机私有工作笔记。入口默认 nohup + setsid，按需补采，自动在两个设备和两个模型上做短测，全部通过才进入正式计时。持续查看 `$RUN/driver.log`、`$RUN/logs`、`$RUN/checks`、进度及 GPU 活动。不要在后台命令返回时宣称完成。

## 异常处理

- 断线后检查原进程、子进程和 GPU。只有全部退出、已有 protocol.json、没有 DONE.json 且输入和实现未改变时，恢复原来的 RUNS、RUN、路径与编译环境后执行 `bash launch.sh "$RUNS" --resume`。禁止并行启动第二份。只补缺失后缀，已通过的记录要复验。
- 若遇路径或权限配置问题，先查找原文件并按记录恢复。遇到代码接口错误时，先保留现场，用新的工作副本做最小适配，记录差异、重新生成清单和运行 selftest，改变测量路径时必须用新 RUN 整批复测。不得取消或弱化审计来绕过失败。AR 不一致、图回退、候选链不符、摘要变化、越界、OOM、设备错误均须保留证据并查因。不得删掉失败题、补造记录、择优重复、混用不同批次或按结果改阈值。

## 验收和交付

核对 `DONE.json` 的 verified 为 true，qual=264、main=2176、cost=1056、profile=128、extra_collection=0 或 64。总计 3,624 或 3,688 条回执，不含预热。每卡 1,812 或 1,844 条。主测 128 条 AR 加 2,048 条投机。运行以下复核，确保服务器全部原始记录和交付压缩包都经独立检查。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PY_ORIG=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["python"])' "$RUN/protocol.json")
"$PY_ORIG" -B verify.py "$RUN"
sha256sum "$RUN/DraftLatch_P0_Results.zip"
```

用中文交付三个结论，按 9B 8K、9B 32K、4B 8K、4B 32K 四格列出三位小数、配对 95% 区间、校正区间及分卡方向。

- 允许超过 5 和 8 枚草稿是否有稳定增益，与 Fixed 的整体增益分别是多少。若区间跨零，说明在哪些条件下证据不足。
- 单目标能否保留吞吐。列出 K15 对 single104、rawU、eq7，eq7 对 raw2，raw2 对 single104，refit15 对 refit1。报告轨迹一致的题数，不混淆单调校正、计算量和训练数据。
- 末次特征、预测决策和主机读回各自的配对增量，以及合图后 jointOLS / jointNo 的收益。GPU event 与 CPU 等待存在重叠，不相加。保留负值和不确定结果。

回报真实总用时、失败和续跑情况、完整回执数及校验结果。交付 `DraftLatch_P0_Results.zip` 和 `REPORT.zh.md` 的本机路径及压缩包 SHA-256。确认归档内含 tables.tex、paired.csv、stages.csv、rates.csv、trajectory.csv、per_gpu.csv 和复算脚本。只交付脱敏结果，私有输入、token ID、权重、设备 UUID、完整日志与私有清单均留在服务器。
