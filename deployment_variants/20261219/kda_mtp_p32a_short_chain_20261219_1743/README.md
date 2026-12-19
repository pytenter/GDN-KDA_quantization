# KDA P3.2a　短链自适应投机解码

[结论](../../../results/kda_mtp_p32a_short_chain_20261219_1743/REPORT.md) · [九张表](../../../results/kda_mtp_p32a_short_chain_20261219_1743/TABLES.md) · [数据和口径](../../../results/kda_mtp_p32a_short_chain_20261219_1743/README.md)

父版本为 `4883acdb35f1fa6cf7ba6083a1861d585773993d`。本目录从 P3.1 独立复制。代码、训练折、采集收据各自有 SHA-256 清单。不要在旧运行目录中覆盖部署。仅使用 32 道已曝光题，所有分类器都在题目隔离的训练折上拟合。

## 本地复算

在包含父版本结果的仓库根目录执行。需要 Python 3.12 和 NumPy 1.26.4。脚本只用 CPU，在新的临时目录中重建结果。可用环境变量 P27、P31、RESULTS 指定三轮结果目录。便携包内已附六份父版本脱敏记录。若本地分支只含 P2.6，脚本会从已存在的父提交 4883acd 读取两份 P2.7 文件到临时目录，按 parents.sha 验证，不改写旧结果。无需 GPU 权重或原文。

```bash
I=kda_mtp_p32a_short_chain_20261219_1743
S=deployment_variants/20261219/$I
python3.12 -m venv .venv-kda32a
.venv-kda32a/bin/python -m pip install numpy==1.26.4
PYTHON=.venv-kda32a/bin/python bash "$S/stats.sh"
```

- [history.py](history.py) 重建 P2.7 的 461 个起点上限、P3.1 的首步停止率和新一轮的抽样位置。每题取输出进度 8 个区间的中点附近真实起点，重复位置只取一次。
- [learn.py](learn.py)、[shared.py](shared.py) 用固定 L2 正则的二元逻辑回归，截距不惩罚，训练折标准化后截在 ±12。标签和输入特征分离。只用严格起点估计成本。第二枚和第三枚各有单独的判据。
- [features.py](features.py)、[whole.py](whole.py) 按题做折外评估。每个长度和熵层内整题抽样，保留所有起点与重复。AUROC 的相等分数各得半分。区间以给定的模型与数据为条件。
- [cost.py](cost.py)、[matched.py](matched.py)、[effects.py](effects.py) 分别计算固定动作及事后最优、实测控制器代价及净收益、同题特征对照。控制器时间由真实决策和预定同一动作的墙钟之差给出，负数也保留。
- [verify_public.py](verify_public.py) 不依赖推理或报表生成模块，独立检查历史特征时序、哈希、折划分、标准化、预测、成本、原始配对、吞吐及事后最优条件。[verify_tables.py](verify_tables.py) 对比复算文件。
- [test_cpu.py](test_cpu.py) 用合成输入测试未知标签、并列分数、按题抽样与事后最优。CPU 检查不能替代私有 GPU 运行记录。

## 原实验主机复跑

需要已验收的原 P3.1 私有目录及其中的 env、模型检查记录、32 条输入 ID 序列和 A1 参考。参考仅供断言。SGLang 运行时、GPU UUID、模型路径、工具链都从原私有环境读取。新目录与原实验同级，使用共享物理 GPU 锁。一个进程仅用一张普通 RTX 4090。需要 tmux、flock、Bash 和原驱动工具链。

```bash
I=kda_mtp_p32a_short_chain_20261219_1743
S="$PWD/deployment_variants/20261219/$I"
export METADATA="$PWD/results/$I"
: "${P31:?Set P31 to the private P3.1 directory on the original host}"
export P31
export DEST="$(dirname "$P31")/${I}_$(date +%Y%m%d_%H%M%S)"
bash "$S/prepare.sh"
cd "$DEST"
tail -n 10 ops/scan01/engine.log
tail -n 15 ops/after-pair01.log
test "$(cat ops/after-pair01.rc)" = 0 && bash archive.sh pair01 "$P31"
```

`prepare.sh` 建立新目录并启动两条 tmux 命令。第二条等待第一条正常退出后执行。即使退出终端也会继续。最后一行只在全部任务完成后执行。收据留在 `ops` 和 `raw`，只取回 `ops/results-pair01.tgz` 及对应 SHA。先在新目录中解包，再运行分析脚本。原始 token、文本、日志、运行时和模型仅留在私有主机。

1. [src/shortmain.py](src/shortmain.py) 按请求写入结果及校验记录。每个阶段先预热，对两题各两个位置核查，完成后再运行采集。[src/short.py](src/short.py) 在实际分段固定三枚轨迹中插入同起点分支，保存输出、状态与 KV 哈希。候选与动作始终独立产生。
2. [advance.sh](advance.sh) 在主流程退出后导出并冻结训练结果，再将 [adapt/decision.py](adapt/decision.py) 和 shared.py 放入新部署的 src。两阶段源码摘要不同。第二阶段沿相同轨迹抵达相同起点，调用真实决策分支与预定动作分支。性能数据只取无探针墙钟。
3. [check_gate.py](check_gate.py) 对每一档分别检查主要特征 F2 的两个独立决策。两者都超过分段 Fixed-2 且各有至少三折正增益才在该档测组合。不得根据结果重选阈值。
4. 若中断，先核对进程与 `ops/*.rc`。原进程退出且源文件和协议未变化时才在该阶段使用新标签，例如重新运行 `bash advance.sh scan01 pair02`。保留原日志和失败目录。程序验证每条已完成请求的签名与哈希。无签名的半写入文件需单独留档，不能当成有效收据。切勿重复启动现役作业。
5. [validate_private.py](validate_private.py) 核对实际环境、先前绑定的权重清单、加载模块、精度、目标和草稿 Graph、逐题 token 及签名。[unpack.py](unpack.py) 只导出哈希和数值记录。对新的一次运行，按 stats.sh 中 history、learn、features、cost、whole、resolution、matched、effects、verify_public、publish 和 conclude 的顺序在新的结果副本中分析。旧结论仅对应已归档数据。

## 本次运行与重试

正式归档是 scan01 加 pair02。pair01 失败并隔离的原因、修复、私有验收边界和合成均值测试见[复测说明](../../../results/kda_mtp_p32a_short_chain_20261219_1743/RECOVERY.md)。上面的新部署命令直接使用修复版本，因此标签从 pair01 开始。无需为复算重新触发历史错误。报告的解释和数值结论专用于这轮冻结记录，不能直接套用到新的测量。
