# KDA P3.2d　短链早停与第三枚追加的组合实验

[中文报告](../../../results/kda_mtp_p32d_joint_20261219_2045/REPORT.md) · [表格](../../../results/kda_mtp_p32d_joint_20261219_2045/TABLES.md) · [数据字典](../../../results/kda_mtp_p32d_joint_20261219_2045/README.md)

本轮从 Git 提交 `032219bde3e1821b3f745ff4a383ceefd4823f65` 取出 P3.2b–P3.2c 的 src，按 probe、optimized 的顺序覆盖，逐文件对照原版 `finalo01.sha`。`parent.sha` 对应原实机最终部署，`source.sha` 对应本次实机。使用独立目录。共享 SGLang、GDN、历史结果与原有未提交改动均保留。

## 只用 CPU 独立复算

从包含相对目录结构的归档根目录或仓库根目录运行。CPU 数据处理使用 Python 3.12 和 NumPy 1.26.4，工作副本放在临时目录。独立复算无需模型、私有输入或网络。首次安装依赖需要已有软件包或可访问包索引。

~~~bash
I=kda_mtp_p32d_joint_20261219_2045
S=deployment_variants/20261219/$I
python3.12 -m venv .venv-p32d
.venv-p32d/bin/python -m pip install numpy==1.26.4
PYTHON=.venv-p32d/bin/python bash "$S/stats.sh"
~~~

- [prior.py](prior.py) 按哈希连接上轮三个对照。[prior_trace.py](prior_trace.py) 从早期固定三枚轨迹重建冻结动作，首枚早停直接返回。
- [tests.py](tests.py) 在 CPU 模拟第一次读回、异步第二次判断和提前结束。核对四折和两遍轮换。
- [lineage.py](lineage.py) 将本次脱敏记录对照 P3.2a 有效状态、A1 输出哈希及上一轮设备。独立进程的物理缓冲摘要另列。
- [analyze.py](analyze.py) 重新从概率和冻结参数计算判定。复核真实深度、接受数量、目标验证宽度和实际交付，输出执行时间成本、分组和区间。[independent.py](independent.py) 使用服务器独立汇总和第二套重采样代码核验。[tables.py](tables.py) 生成可读表格。

## 在已配置的私有服务器上重新执行

需要与上一轮相同的私有 P3.2a、P3.2b 目录、原模型和 MTP、项目版 SGLang、工具链以及空闲的原 RTX 4090。单独安装同版本上游 SGLang 无法重建已修改的 ReplaySSM 后端。只使用已曝光 32 题。完整记录保留在运行机，归档不包含账号、模型、提示或输出文本。先在服务器设置 PROJECT 指向本轮工程根目录，RUN 指向原有 run 的绝对路径。以下命令会创建新的实验目录并实际使用一张 GPU。

~~~bash
set -euo pipefail
umask 077
I=kda_mtp_p32d_joint_20261219_2045
A="$RUN/kda_mtp_p32a_short_chain_20261219_1743"
B="$RUN/kda_mtp_p32b_execution_20261219_1836"
NEW="$RUN/$I-rerun-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$NEW" "$NEW/results"
cp -pR "$PROJECT/deployment_variants/20261219/$I/." "$NEW/"
cp "$PROJECT/results/$I"/{inputs.csv,assets.json,models.json,anchors.json,short.json,protocol.json,prior.json,prior_actions.csv} "$NEW/results/"
cd "$NEW"
sha256sum -c source.sha
bash prepare.sh "$A" "$B"
T=$(date -u +%Y%m%dT%H%M%SZ)
bash start.sh "replay$T" replay
tmux new-session -d -s "p32d-queue$T" "cd '$NEW' && bash queue.sh replay$T online$T conditional$T >ops/queue.log 2>&1"
~~~

[prepare.sh](prepare.sh) 核对权重、输入和原始轨迹。[src/single.sh](src/single.sh) 取得同卡排他锁。[queue.sh](queue.sh) 等待引擎和外层进程退出。[gate.py](gate.py) 复读每个封存请求和起点，先验证、后做分支判断。回放排名不决定是否进入 32K。32K 的 Joint 总交付量除以总时间必须严格超过 P2、DF0、OF1，才允许 8K。GPU 阶段正常结束后，在该私有目录执行下面的导出命令。

~~~bash
bash fetch_help.sh replay
bash fetch_help.sh 32K
if test -s results/8K_gate.json; then bash fetch_help.sh 8K; fi
~~~

[private_recompute.py](private_recompute.py) 在服务器直接读取逐条原始回执，校验引擎输出、时间分母与代码快照。将生成的 `ops/*.tgz` 数值包解压到重新构造的独立 results 目录，结合配置和父版本数据运行 `lineage.py`、`analyze.py`、`independent.py` 和 `tables.py`。新实测时间会变化，仅本次冻结记录可以用 `stats.sh` 逐字节比对。

如发生中断，先检查 GPU 锁、外层和引擎退出状态与日志。保持代码、权重和协议不变，在原运行目录用未占用的新标签重新 `bash start.sh 新标签 replay` 或 `bash start.sh 新标签 32K`。8K 仅限原条件成立。已封存请求按输入、源码和哈希复查后跳过。未封存的单边文件先留存并检查，不认作成功。累计回执应按每个分片的真实作业号复核。改变源码需另建目录。

## 主要实现

[src/decision.py](src/decision.py) 只捕获 F0_1 和 F1_2 两个预测图，标准化、裁剪、均值、对数和严格大于沿用原版。第一枚使用 DF0 的既有同步动作读回。第二枚走 [src/ahead.py](src/ahead.py) 的 O 路径，复制到固定页主存后先构造三位置验证输入，直到实际发射验证图前才等待对应事件。若要追加第三枚，舍弃未发射的临时验证输入，执行一次第三枚延伸并验证四个位置。

[src/controller.py](src/controller.py) 初始化一次链，[src/worker.py](src/worker.py) 核对每轮单次目标验证、单次 KDA 提交和一次真实草稿延伸。将预测结果写入既有记录中的空闲槽，不额外发射概率计算。在线四组每轮都做一次小的设备内日志拷贝，P2 写空记录，首枚停止只复制首行。结束计时后再取回数值。没有在第二次判断后新增全设备同步。

[src/short.py](src/short.py) 与 [src/arms.py](src/arms.py) 负责分支恢复、有效状态核对和配对计时。[src/natural.py](src/natural.py) 负责原生自由生成、方法轮换和请求封存。继承的旧研究工具只留作源代码追溯，没有启动训练或其他研究方向。
