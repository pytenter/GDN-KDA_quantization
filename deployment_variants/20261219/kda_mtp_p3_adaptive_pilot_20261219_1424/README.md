# Ling-3.0-tiny 自适应 MTP 实验（KDA P3.0–P3.1）

本目录是独立的 P3.0–P3.1 部署。沿用仓库提交 `f6394fc5e48925beb56652b5fc8f57fba166ac9f` 中的 KDA P2.7 和 GDN 组件选型代码。实验仅覆盖公开过的开发题。私有输入、输出 token 和引擎日志留在原 KDA 主机的实验目录。

[中文报告](../../../results/kda_mtp_p3_adaptive_pilot_20261219_1424/REPORT.md) · [六张实验表和逐请求记录](../../../results/kda_mtp_p3_adaptive_pilot_20261219_1424/README.md) · [运行协议](../../../results/kda_mtp_p3_adaptive_pilot_20261219_1424/protocol.json) · [失败与恢复](../../../results/kda_mtp_p3_adaptive_pilot_20261219_1424/history.md)

## 用公开记录在 CPU 上复算

从仓库根目录执行以下命令。复算使用 Python 3.12.15 和 NumPy 1.26.4 验证过，无需模型、题面或 GPU。

```bash
python3.12 -m venv .venv-kda-p3
.venv-kda-p3/bin/python -m pip install numpy==1.26.4
.venv-kda-p3/bin/python deployment_variants/20261219/kda_mtp_p3_adaptive_pilot_20261219_1424/reproduce.py
```

[复算脚本](reproduce.py) 先对照 [GPU 门禁的源码哈希](source.sha)、[七个会话](../../../results/kda_mtp_p3_adaptive_pilot_20261219_1424/sessions.csv) 和 [P2.7 的 A1 记录](../../../results/kda_mtp_p26_p27_20261219_1012/natural.csv)。它逐条核对输入哈希、输出哈希、长度和停止原因，再在临时目录从逐请求、逐轮记录和分项诊断重建六张主表。它还会用 P2.7 公开的同前缀数据重算 1,844 个决策，并独立验证 10,000 次按题分层重采样的区间。复算成功时，17 个输出文件与归档逐字节一致。

纯解码统计扣除每条请求的首包。每档 16 道题各测两次，以总交付 token 数除以总耗时。重复测量保留在题内。原生 Fixed-2 和分段执行在运行开销上有差异，不能将相对 Fixed-2 的全部增益归给动态选深。参见 [同深度诊断](../../../results/kda_mtp_p3_adaptive_pilot_20261219_1424/T5_controller.csv) 和 [首步决策上界](../../../results/kda_mtp_p3_adaptive_pilot_20261219_1424/first_bounds.csv)。

[控制器参数](../../../results/kda_mtp_p3_adaptive_pilot_20261219_1424/models.json) 仅含本轮拟合的线性头、成本和训练划分。目标模型与 MTP 权重、输入正文、生成 token 序列、监控日志和私有环境均未发布。服务器使用实际 token 序列进行核验，公开数据通过哈希复核。公开目录分别提供 SHA256SUMS。

## 在原环境复跑 GPU 实验

以下命令使用 Bash，需原有私有文件和已授权的空闲 GPU。训练清单见 [GDN 的 128 道训练题索引](../../../results/gdn_mtp_component_selection_20261217_2025/training.csv)。

使用既有 SGLang 0.5.19 部署、单张普通 RTX 4090 和 P2.7 的同一组模型文件。在仓库外新建空的运行目录。先设定 `P2` 为旧 P2.7 私有目录，`DEPLOY` 为本目录，`RUN` 为新的工作目录，`GDN_TRAIN` 为原 GDN 128 题训练清单，`GDN_IDS` 为对应训练题的私有 Qwen token 文件。旧输入文件中仅含已选用的 32 道开发题。

```bash
set -euo pipefail
umask 077
mkdir "$RUN"
cd "$RUN"
mkdir -p private/reference private/extra ops cache raw frozen results
cp -R "$DEPLOY/src" "$DEPLOY/post" .
cp "$DEPLOY"/{launch.sh,main.sh,monitor.py,finish.py,offline_finish.sh,source.sha} .
sha256sum -c source.sha
cp "$P2"/private/{env,inputs.json,checks.log,weights.sha,weights.rc} private/
cp "$P2"/raw/r1-*-A1.json private/reference/
cp "$P2"/results/{assets.json,inputs.csv} results/
cp "$P2"/results/{features.csv,labels.csv,strict_branches.csv} frozen/
cp "$GDN_TRAIN" frozen/previous_train.csv
cp "$GDN_IDS" private/previous_train.json
source private/env
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$PY" src/train.py
"$PY" src/plan.py plan
"$PY" src/train_input.py
"$PY" monitor.py --watch >ops/monitor.jsonl &
watch_pid=$!
bash main.sh >ops/main.log 2>&1
receipt=$(ls -t ops/main.*.rc | head -1)
stamp=${receipt#ops/main.}
bash offline_finish.sh "${stamp%.rc}"
wait "$watch_pid"
```

`private/env` 沿用 P2 的 P2_HOST、P2_GPU_UUID、P2_TOOLCHAIN_ROOT、P2_TARGET、P2_DRAFT、P2_REF_TOKENIZER 和 PY。不得在同一目录并行启动多个实例。复跑前核验旧权重校验清单和运行时版本。脚本检查物理 GPU 空闲、主机、权重收据和独占锁。训练采集和正式计时分别写入独立文件。中断后在同一目录执行 `bash main.sh`，保留既有完成收据。校验失败先核查该任务的日志及快照。无校验文件的半成品需要另存后再恢复。修改数值路径或模型后使用新目录。

## 科学实现

- `runner.py` 和 `worker.py` 以 P2.7 的同一引擎接入。A 仍走 A1 普通解码，B 走原生 Fixed-2。投机验证用 16 路全历史目标 MLA，每次接受后在 FP32 KDA 状态上按接受前缀合并。32 是 ReplaySSM 槽数。草稿提交后延伸沿用 16 路 MLA，未改变提案或目标权重。
- `controller.py` 和 `v3_segments.py` 从真实 prefill 或上一轮实际最后一个接受位置取得 MTP logits。每次只执行需要的下一个草稿段，使用第 1 至第 m 位的最大 softmax 概率。每档验证图有 k+1 个有效位置。候选之外的 15 槽准备空间不参加目标验证。每次决策保留一次真实 GPU 到 CPU 的动作读回。
- `fit.py` 和 `train.py` 沿用 GDN F1b 多输出线性分类头。四折按开发题分离，额外训练题全程仅用于训练。每个观察位置预测连续接受到各位置的无条件概率，首拒以后的连续接受标签为零，接受满 15 枚时不构造第 16 枚标签。补采阶段每题上限 192，去除剩余少于 16 的轮次。费用按训练折、长度分别拟合，取 15 档三次实测平均秒数的线性回归。价格为对应训练折固定深度总体吞吐的最大值。每次最大化 1 加到 k 的累计生存概率，再减去价格与拟合秒数的乘积。未加第二次控制费。
- `actions.py` 复用 GDN 动作。先限制候选集合，然后取最优深度。若最优深度为 m，则按规则决定立即停止或再出一枚锁定。若最优为 m+1，直接锁定该值。若更深则只多观察一枚。现有四种自适应方案共享同一份按折加载的参数。
- `checks.py` 从同一提交状态恢复目标与草稿 KV、KDA 和卷积，对照正常、首拒、中拒和全接受。独立诊断区分真实控制器、预定相同深度的分段图、相同深度原生图、固定两枚。特征、预测、成本和动作在独立图内打点，读回等待包含尚未完成的 GPU 工作，与 GPU 分项重叠。切图为主机切换 SGLang 状态的耗时。正式主表以流式实际交付量和墙钟总时长计算。

## 逐轮字段

编码后的逐轮记录按 seq 与逐请求表连接。投机轮次每行依次为 k、接受草稿数、实际交付数、此前交付数、目标验证宽度、动作序列。每个动作依次为观察深度、预期效用最大的深度、实际动作，负一表示继续观察。首包之后逐轮统计，EOS 或长度裁剪时实际交付量可能小于接受数加一。A 无投机动作。
