# DraftLatch P0 · 双 RTX 4090 补测

将 `DraftLatch_P0_2x4090_Codex.md` 发给能登录原实验服务器的 Codex，同步提供本压缩包。先读 `AUDIT.zh.md` 查看历史证据，`PROTOCOL.zh.md` 列出每个对照、指标和统计解释。一次启动会自动串联开发轨迹复用或补采、资格校验、正式计时、插桩和结果复算。预热排除在计数外。

## 最短启动步骤

在 Linux 的原私有实验环境中解压，进入本目录。把 `RUNS` 设为存放各批私有实验目录的绝对路径，通常是原 `gdn_p1_p2_20261223_1846_r2` 的父目录。建议留至少 30 GiB 可用空间。两卡以物理索引 0、1 及 UUID 绑定。主机须能使用原编译器和驱动、bash、GNU coreutils、setsid、nvidia-smi、Python 3.10+ 和原推理环境。

```bash
set -euo pipefail
umask 077
: "${RUNS:?set RUNS first}"
export RUNS="$(realpath "$RUNS")"
sha256sum --quiet -c CHECKSUMS.sha256
bash launch.sh "$RUNS" --check
export RUN="$RUNS/draftlatch_p0_$(date +%Y%m%d_%H%M%S)"
bash launch.sh "$RUNS"
python3 -B status.py "$RUN"
```

`--check` 检查两卡、源文件、权重、题单及可用的训练轨迹，在临时目录试做部署副本并清理，不执行推理。无训练轨迹时检查会显示 collect，实际运行再补采。主命令用 nohup 与 setsid 放入后台。请记下其打印的 RUN 路径。需要前台阻塞运行可设置 `FOREGROUND=1`。只检查包内排程和 CPU 算法时，在有 NumPy 的环境下运行 `OPENBLAS_NUM_THREADS=1 python3 -B selftest.py`。

## 私有依赖与定位

|变量|默认值或用途|
|---|---|
|PREVIOUS|`$RUNS/gdn_p1_p2_20261223_1846_r2`，需要 manifest.private.json、deploy/P2/{9B,4B} 原始 src、冻结模型头、输入及 plans/formal0.json、repo 下的权重清单|
|CT_ORIGIN|从 `$PREVIOUS/ops/origin` 读取。可信 base.sh 提供 PY、V 和 M，V 下有 src/env_gpu.sh 及 models/Qwen3.5-9B，M 指向 4B|
|PANEL|首选 `$RUNS/gdn_formal_4090_20261225_135850` 的 speed 子树，传父目录。亦可传原已校验的私有输入 gzip，另设 PANEL_SHA|
|SPEED_DIR|次选 `$RUNS/gdn_speed_tau40_holdout_20261225_121308`，需 seal.json 和清单所指原件|
|SPEED_ROOT|以上均不可用时，按 `holdout.py` 使用原本地高熵池、模板和 parquet 或 SPEED_TOKENS 重建。同名路径可用 HOLDOUT、INVENTORY、TOKENIZER_DIR、SPEED8_PARQUET 和 SPEED32_PARQUET 覆盖|
|P1_DIR、P01_DIR|分别默认指向 `$RUNS/gdn_tau40_pred_cost_20261225_091236`、`$RUNS/gdn_p01_gpu0_20261225_2247`。需原始 9B 逐轮记录，公开统计压缩包不能直接训练|
|DEV_TOKENS|仅在 r2 内缺开发输入时指定可信历史 input-tokens.json，每条均验摘要|
|DL_PORT|默认 49710，两卡另使用基址 +1、+10、+11。若冲突在新批次开始前设置|
|NEW_HOST|仅在已核实原私有部署迁移、原环境脚本来源和两卡映射后可显式设为 1。不会跳过模型、引擎、冻结配置和在线校验|

本包依赖原项目私有推理栈，不包含模型、完整 SGLang 分支、私有题面和原始输出。公开仓库单独克隆不能复现该部署。若需要从原机导出仅 SPEED 的输入，在原机执行 `python3 -B panel.py "$PANEL" "$PRIVATE/private-speed.json.gz"`，记录输出的摘要并将文件留在授权私有环境。没有授权时不要搬运私有数据。

## 运行、故障和复核

- 主日志为 `$RUN/driver.log`，阶段日志在 `$RUN/logs`。查看 `python3 -B status.py "$RUN"`。同一 RUN 及同一父目录内的本包作业使用互斥锁。检测到已有计算任务、显存占用过高或端口冲突时等待。不要终止其他作业。
- 只有确认原进程和 worker 均退出、批次尚未完成、已生成 protocol.json 时，设置原来的 RUN、RUNS 和原环境，执行 `bash launch.sh "$RUNS" --resume`。已经完成的请求会按计划前缀和摘要核对，部分阶段只补缺失后缀。启动重试前检查日志。普通连接或端口故障最多额外重试两次。
- 若更改包、编译配置、驱动、卡序、测量逻辑或题单，保留失败目录并改用新 RUN。禁止为获得正向结果而挑题、重排、删回执、放宽阈值或拼接旧计时。中途出现分歧时保留 `*.divergence.json`、错误日志和错误请求。遇到设备错误或计数、哈希不匹配，先查原因。
- 完成以 `DONE.json` 的 verified 和结果包摘要为准。旧失败记录可能保留。使用同一解释器执行以下复核，不能把后台启动、进度满额或 CPU 自检通过当成 GPU 完成。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PY_ORIG=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["python"])' "$RUN/protocol.json")
"$PY_ORIG" -B verify.py "$RUN"
sha256sum "$RUN/DraftLatch_P0_Results.zip"
```

归档为 `$RUN/DraftLatch_P0_Results.zip`，同级 `REPORT.zh.md` 可直接阅读。结果包包含方法表、配对区间、轨迹摘要、成本分解、三线表和 CPU 复算脚本。解压进入 DraftLatch_P0_Results 后运行 `sha256sum --quiet -c SHA256SUMS` 和 `python -B score.py`。为避免末位差异，复算用原 NumPy 版本和单线程 BLAS。只交付脱敏结果。原始回执、设备信息、私有路径、题面和日志留在服务器。
