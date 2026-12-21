# Ling KDA P3.3a　第三枚草稿的增量信息与实际成本

[离线结果](../../../results/kda_mtp_p33a_overnight_20261219_2258/README.md) · [历史计划](plans/schedule.json)

本次仅发布历史实现与已取回的离线记录。未取得完整的 GPU 计时归档。下列复跑命令需要私有历史部署和当时的结果清单，请先设置 P2_GPU_UUID 指向已核验的设备。PROJECT 中下文复制的八份输入清单须从原始私有归档另行提供。

## 复现

保留私有历史部署与其 Python 环境、SGLang 定制源码、原 GPU 和冻结输入。设置 PROJECT 为含此次代码及 results 的根目录，REF 为指定 Git 提交的只读副本，RUN 为历史运行目录的父目录。使用未占用的新目录。

```bash
set -euo pipefail
umask 077
I=kda_mtp_p33a_overnight_20261219_2258
D=kda_mtp_p32d_joint_20261219_2045
A=kda_mtp_p32a_short_chain_20261219_1743
B=kda_mtp_p32b_execution_20261219_1836
new="$RUN/$I-$(date +%Y%m%d_%H%M%S)"
mkdir "$new" "$new/results"
cp -R "$PROJECT/deployment_variants/20261219/$I/." "$new/"
cd "$new"
cp "$PROJECT/results/$I"/{assets.json,inputs.csv,short.json,anchors.json,models.json,protocol.json,prior.json,prior_anchors.json} results/
sha256sum -c bundle.sha
python3 make_schedule.py "$REF" rebuilt
diff -r plans rebuilt
bash prepare.sh "$RUN/$A" "$RUN/$B" "$RUN/$D"
bash p33 test
bash p33 start
```

使用原归档单独复算基线时，运行 `python3 prior33.py "$REF/results/$D" "$REF/results/kda_mtp_p26_p27_20261219_1012" <新建输出目录>`。要求 NumPy。原始二次审计保留在 ops/，本次先用 qual02 验证时序，随后启动 capture01，并用 bridge 将已启动的采集交接给总控。新目录直接使用 start，自动包含对齐和采集。环境与模型以 private/parent 的实际 manifest 为准。

## 数据与代码

- [hidden33.py](src/hidden33.py) 核对目标行与 NEXTN 第二枚 LM 输入。采集模式只使用固定深度 3。固定三枚下保留的临时分数槽没有装载 OF1 权重，分析程序只读取 p1、p2，按原折重算 H0，再与 P3.2d 原始 GPU 分数和同步 OF1 对照。所有大向量按题保留在 raw/capture。
- [train33.py](train33.py) 生成分开的特征表和标签表。对每项固定头和折分别拟合。scipy 的逻辑回归目标为损失和加 50 倍权重平方和，截距不惩罚。MLP 以 PyTorch CPU 训练。frozen/heads 包含可直接部署的折外预测参数。表中所有条件子集指标仅用于事后计算。
- [inference33.py](src/inference33.py) 在原 GPU 图中用折外参数做推断。各方法在预填充阶段装入对应折，选择 T 的路径在每次验证保留下轮目标向量。M 来自原生草稿延伸的 carry。未进入第三枚路径时不运行第三枚前向。
- [arms.py](src/arms.py) 与 [short.py](src/short.py) 逐个恢复相同快照，测一次真实执行，包括目标验证与提交后延伸。方法间的核查、恢复和日志不计时。预定分支的时间拼接只作离线评估。
- [natural.py](src/natural.py) 逐条执行冻结的自然请求和独立 A/A。使用相同方法标签的实际运行顺序见 plans/。以总交付除总时间，排除首个非空包。
- [supervise.py](supervise.py)、[gate33.py](gate33.py)、[report33.py](report33.py)、[independent33.py](independent33.py) 分别负责互斥和恢复、阶段核查、按题统计和独立读取回执。每题或回放起点写入独立目录，最后写入 seal.json。无有效签名的单边文件不计入完成。
