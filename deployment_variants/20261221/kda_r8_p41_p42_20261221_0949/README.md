# Ling KDA · R8 P4.1 与 P4.2

本轮仅在原授权实验环境运行。结果目录与代码目录同名，原始证据留在运行端。小表和解释见 REPORT.md。标识在 protocol.json，版本、参数和各进程源码摘要在 manifest.json。两张卡以 A、B 表示，物理绑定保留在私有目录。

## 复核脱敏结果

从代码目录运行下列命令。RESULTS 指向已取回的同名结果目录。需要 Python 3.11 或以上与 NumPy。独立程序直接从整数时钟重建固定曲线和 Oracle，用计数权重重建配对区间，逐行校验自然轨迹。stats4.py 另从请求表和成本配对表复算。

```bash
(cd "$RESULTS" && shasum -a 256 -c CHECKSUMS.sha256)
python3 -B recompute4.py "$RESULTS"
python3 -B stats4.py "$RESULTS"
```

T1 为覆盖、加载与采样状态，T2 为 15 档和 7 个 Oracle。T3 包括各折的 14 × 15 个位置，T3_bounds 的解析上界和离散扫描分别保留。T4 的旧拟合信息来自相同价格的原始 costs.csv。T5 是不含控制费用的折外回放。T6 为相同分段的控制开销。T7 及附表为主卡和复核卡独立的自然配对。T8 是预注册的两项主比较。CSV 保留精度，报告保留三位小数。

- fixed_times.csv 保留三次纳秒和独立 GPU Event 诊断。整轮与子区间可能嵌套。early_stop.csv 含每题首起点的 1、3、5 枚检查。
- external_coverage.csv 区分有效和末段不足 16 枚的轮次。oof.csv 的动作三元组依次表示已见枚数、得分最高的深度、执行动作。−1 表示继续观察。
- cost_wall.csv 按方法、起点、遍次和步别保留整数墙钟。cost_pairs.csv 按步别取中位数。cost_audit.csv 保存同动作一致性。预定路径只复用实际段边界，控制器不读取封存的后续概率。
- requests.csv 的 seq 与 jobs.csv 和 rounds.csv.gz 联结。每轮 L 为接受草稿，N 为裁剪后交付，raw_N 为裁剪前提交。actions 以竖线分隔，单次判定按 m、best、action 编码。无决策的固定组为空。
- 每个输入档的自然解码使用总交付减首包除以总墙钟减首包时间。比较先分档，再对两档比值取等权几何平均。卡 B 不进入主卡的分母。绝对速度和开销不可跨卡相减。
- 公开材料可复算汇总。逐 token、当前置信度、目标文件、图、训练特征、真实阶段退出和进程绑定的原件仅能在授权机核验。

## 原始实验恢复

在私有运行目录执行。先检查状态，再按需恢复。全量核验仅在所有阶段结束后执行，不产生新 GPU 请求。

```bash
bash p4.sh status
bash p4.sh resume
bash p4.sh verify
```

## 全新运行

仅在有原私有依赖和相同授权分配的环境执行。代码基线为 11a6112e3171603ff4c1d4257664cbbae31cf2ee。先在原始完整仓库运行 python3 -B deployment_variants/20261220/verify_release.py。按需使用同目录 prepare_inputs.py --out 在库外准备依赖。将本目录复制至带新名称的私有运行目录，使用原 SOURCE_RUN、FZ、AZ，保留它们的物料和源文件。启动前必须确认与原授权分配相同的两卡都空闲。若私有主机和显卡登记不符合，脚本会终止。不要在本轮已经完成的目录重复执行预检。

```bash
umask 077
bash preflight.sh
source env4.sh
"$PY" -B prep.py collectA collectB cost naturalA naturalB
"$PY" -B math4.py
bash p4.sh observers
touch ops/cpu_ready ops/eval_ready ops/report_ready
bash p4.sh start
bash p4.sh status
```

采集并行开始，四折控制器冻结后才能开始 GPU 实测。每台引擎启用独立单卡锁。成功请求通过散列与原始时钟校验后封存。中断留下已完成最小请求和原始尝试。核验失败不得手工生成通过标志。原始运行的两条观察进程在启动后独立挂入，新的 observers 命令完成同样工作。复算用独立程序 independent4.py。它读取原始收据，验证成功后输出 verification.json 和 CHECKSUMS.sha256。重新整理已核验的报告时可在原始目录显式运行以下命令。

```bash
source env4.sh
"$PY" -B report4.py
"$PY" -B independent4.py --write
```

没有原样本、特征、权重、机器标识或完整日志的分发包。没有训练或导出新 R8。
