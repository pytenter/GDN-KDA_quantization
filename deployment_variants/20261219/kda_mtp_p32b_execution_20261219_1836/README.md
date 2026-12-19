# KDA P3.2b　短链投机解码的执行开销

[研究结论](../../../results/kda_mtp_p32b_execution_20261219_1836/REPORT.md) · [九张表](../../../results/kda_mtp_p32b_execution_20261219_1836/TABLES.md) · [数据字典](../../../results/kda_mtp_p32b_execution_20261219_1836/README.md)

实验从 P3.2a 的提交 `443bdd7a3d7515b6da0c487f5a0897e54575bd86` 取部署与结果，核对 [parents.sha](parents.sha)。原工作树的本地分支仍在较早的提交 661aa79，保留原有未提交改动。此次仅在独立子目录工作。未改共享 SGLang、模型或 GDN。分析使用 Python 3.12、NumPy 1.26.4。

## CPU 复算

在项目根目录或解压后的包根目录执行。归档附上复算需要的父版本文件。无需访问服务器、模型或原文。脚本把结果复制到临时目录，重建并比对校验和。

```bash
I=kda_mtp_p32b_execution_20261219_1836
S=deployment_variants/20261219/$I
python3.12 -m venv .venv-b
.venv-b/bin/python -m pip install numpy==1.26.4
PYTHON=.venv-b/bin/python bash "$S/stats.sh"
```

- [prior.py](prior.py) 将历史测量、起点、动作三方连接。用旧的逐次墙钟重建开销。
- [online.py](online.py) 从自然生成请求与逐轮数据重算速度、接受、交付、配对区间。总交付与总时间分别相加。保留全部尾轮。
- [cause.py](cause.py) 分析强制动作和单独的事件时间线。[gaps.py](gaps.py) 用 GPU 事件关联 ID 重建两张图之间的活动区间并集。
- [estimate.py](estimate.py)、[accept_stats.py](accept_stats.py)、[ablate.py](ablate.py) 从本轮实测单轮墙钟计算净吞吐、预算、离线选择上限和分步优化效果。仅比较冻结策略。事后上限不参与生成。
- [verify.py](verify.py) 按历史轨迹逐前缀重建折外预测并核对有效状态。[independent.py](independent.py) 用另一套汇总与重采样代码复核服务器独立总数和区间。精度和运行配置分别核对。
- [all.sh](all.sh) 是执行以上步骤的顺序。[tables.py](tables.py) 生成九张表。中文解释仅对应本次归档，复测后须依据新结果重新判读。

## GPU 原环境复跑

本实验依赖授权服务器上的私有 P3.2a 工作目录、32 题 token 化输入、历史 A1 参考与固定三枚轨迹、42 项已校验的既有模型和工具链。公开包未附这些内容。原环境为普通 RTX 4090、PyTorch 2.9.1+cu128、Triton 3.5.1 和项目部署版 SGLang 0.5.19。上游文件摘要见各阶段的 environment.json。仅有版本号无法重建已适配的后端。

以下在服务器执行，`PROJECT` 是包含本次代码和结果的项目根目录，`BASE` 为私有 P3.2a 运行目录的绝对路径。新建同级目录，保留原有记录。运行前检查原分配卡空闲，脚本也会检查 UUID、显存和文件锁。复跑使用 [run.sh](run.sh) 和 [src/single.sh](src/single.sh) 串行启动，每阶段保留源代码快照、日志、退出码和逐请求封存记录。

```bash
set -euo pipefail
I=kda_mtp_p32b_execution_20261219_1836
NEW="$(dirname "$BASE")/${I}_rerun_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -m 700 "$NEW"
cp -pR "$PROJECT/deployment_variants/20261219/$I/." "$NEW/"
cd "$NEW"
mkdir results
cp "$PROJECT/results/$I"/{anchors.json,inputs.csv,short.json,models.json,assets.json,protocol.json} results/
bash prepare.sh "$BASE"
bash advance.sh nat02 b01 probe
bash advance.sh b01 o01 opt
bash fork_gate.sh o01 finalo01
```

`prepare.sh` 启动自然生成，后两条 `advance.sh` 等待上阶段成功退出并加载对应覆盖层。最后一条等待配对回放通过后，以当次实测吞吐决定是否启动闭环。协调脚本可在 tmux 内串行运行。已封存的请求只在源码、配置和原始 SHA 一致时跳过。故障重启应使用新标签，先核查未封存项。同一运行目录不能混用不同版本。完成后检查各实际阶段的两个退出码和 pass.json。下面的归档与复算命令适用于这次两种方法均过门槛的执行。

```bash
source private/env
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
for phase in natural probe opt closed; do "$PY" unpack.py "$phase" out; done
"$PY" gaps.py ops/b01 out
"$PY" private_audit.py out/recheck.json
cp frozen/{decision,eligible}.json out/
cp results/* out/
```

仅带回 out 中的脱敏结果。完整日志、授权环境文件、模型、参考解码、原始 profiler 文件和逐 token 输出留在服务器。若门槛未通过，应省略 closed 并记录实际覆盖，不能套用本轮 T8。

## 各阶段实际代码

1. `src/` 对应 nat02。原生两枚使用引擎原始固定路径，分段两枚用 `Q` 与 `preset=2`，两者均不做预测或动作读回。每题每轮输出均在计时外对照 A1。
2. 在新副本中按文件覆盖 `probe/*.py`，得到 b01。[动作干预](probe/arms.py) 与 [决策](probe/decision.py) 将只打分、只等待、读回后强制和原动作分开。只等待组读取第二枚刚产生的设备标量。时间线使用 [外部事件](probe/line.py) 和 [独立短测](probe/kin.py)。正式墙钟分支不启用这两类诊断。
3. 再覆盖 `optimized/*.py`，得到 o01 和 finalo01。[ahead.py](optimized/ahead.py) 在第二枚与原冻结预测图排队后把动作异步写入锁页内存，在主机等待前构造两枚链的工作缓冲。H 在构造后等待，M 在预备目标元数据后等待，O 在目标图发射前等待。此时模型执行和持久状态提交都尚未开始。若决定追加，放弃暂存的宽度 3 准备，恢复调度计数，只在此时生成第三枚，按宽度 4 走原验证和提交。若停止，执行宽度 3。每轮断言恰好一次真实目标图和一次提交。该接入限定单请求、top-1、无语法约束、关闭额外计划流及原始 no_buffer 设置。
4. [配对测试](optimized/arms.py) 使用已验证的相同快照恢复、切图、提交、更新下轮种子和外侧同步。未采用投机预测的新路径同样记录真实发图。各阶段中继承父工程未被调用的历史工具只为核对源哈希，入口限制为四个实际模式。没有训练、重新标定或其他数据读入。

## EF2 闭环异常复查

发现 EF2 在线很少追加第三枚后，另开同卡同参数诊断。运行器在决策执行后读取每轮两枚草稿的最高概率、控制器概率及真实历史特征。额外同步只用于诊断，未更新上面任一正式计时文件。该步骤依赖上面四组闭环的实际回执，以下命令在 GPU 工作目录中依次执行。

```bash
bash diag.sh
# 等待 diagnostics/ops/hist01.rc 存在且为 0
bash check_run.sh
```

[feedback.py](feedback.py) 做两种核验。逐轮还原最近 8 轮特征，根据冻结参数在 CPU 重算概率和决策。再取本次自然轨迹与 P3.2a 分段三枚轨迹共同进入的输出位置，固定本次已观测的两个置信度，只替换此前已完成的历史特征。这是机制诊断，无目标标签进入决策，不能据此报告另一策略的实际吞吐。
