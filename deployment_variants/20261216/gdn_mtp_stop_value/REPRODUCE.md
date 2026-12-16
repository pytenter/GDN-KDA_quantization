# GDN MTP Stop-Value Study 复算说明

2026-12-16。本轮是 CPU 同前缀回放。独立归档包（不随公开代码发布）已包含严格面板、历史分折模型、成本表、逐深度提交和实测时钟。无需网络访问模型、GPU、远程推理或原始题目文本。离线安装依赖需预先备好对应平台的 wheel。耗时单位为秒，另有标注的列除外。

## 解压后在包根目录运行

推荐 Python 3.12。原机为 macOS arm64、Python 3.12.15、NumPy 1.26.4、SciPy 1.15.3、Torch 2.9.1、Matplotlib 3.10.6。只跑 CPU，BLAS 和 Torch 设单线程。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r code/requirements.txt
PYTHON="$PWD/.venv/bin/python" bash code/run.sh "$PWD/clean-replay"
```

仓库内已有原始目录时可直接执行以下命令。参数用全新输出目录，以免覆盖旧结果。

```bash
PYTHON="$PWD/run/gdn_query_state_reader_20261213T0556Z/.analysis-env/bin/python" \
  bash deployment_variants/20261216/gdn_mtp_stop_value/run.sh "$PWD/local-stop-verification"
```

结果在新目录的 results/REPORT.html 和 results/REPORT.md。run/logs 保留各阶段输出。包内 run/ 是参考收据，results/ 是参考统计。完整性可在解压根目录用 `shasum -a 256 -c SHA256SUMS` 检查。校验表与 ZIP 外部哈希各自独立。核验程序读取本次刚训练出的可信参数，勿将外部来源的 pickle 替换到训练输出中。

## 数据与来源

历史代码比对基准为 301d07f22ce8330359eb36bf5b6c39caee302049。新程序单独保存，原始逐文件哈希见本地 manifest.json。原始恢复依赖在 data/sources.json 与 data/additional_sources.json 中按仓库相对路径记录。prepare.py 用于在保留 V3、V4、Oracle Lock 源运行的工作站上做初次导入和抽取历史函数，读取 V、J、L、OUT、R 环境变量。首次提取任务类型还需 PyArrow。便携复算不执行该步骤。frozen.py 收录已有 CPU 函数，移除项目内导入并将重名的 fit 入口改为 fit3。

- data/strict.npz 按 panel、prefix 排序。行号即 id。含 key、原题 ID、输入哈希、前缀哈希、长度、上下文、折、严格 L、实际 n、时钟 clocks、均值 t、15×8 个草稿特征 x。V4 只有第零次时钟，余列 NaN。V4 的 round 和 hist 来源为连续历史，V3 不用历史列。
- data/initial.npz 给出 14 个决策深度的外折预测和原动作。data/prior.npz 为基线逐前缀账单，B 与 A 各列依次为 k、已计费秒、判断数、提交数。v2、svip-opt、dloop-full 依次为 k、费用、判断数，负判断数表示未归档。data/speed*-*.json 为原一级模型及成本本，data/AR.csv 仅作在线参考。
- run/stops-组-掩码.npz 保存不同训练侧掩码的原轨迹。掩码第 j 位为 1 表示可用第 j 折。正动作 k 表示 LOCK(k)，负动作 −b 表示继续 b 步，0 为占位。results/stops.csv 的 path 是全深度动作向量，包含未访问的深度。还原实际顺序从 1 开始，遇负数向前跳 b，首个正数为终点，不续读。
- run/models/ 每个长度、留出计时和测试折有一套模型及验证选择。JSON 含选择和规格，pkl 含参数，NPZ 的 idx 指向 strict.npz。各方法的六列依次为动作编号 0/1/2/3 对应 d=0/1/2/4、三个预测分数、到期特征与辅助费、定价。非法位置用 legal 过滤。校准后生存矩阵和 M2/M6 风险输出在 pkl 内。history_F* 仅对 V4 读取，主面板不评价这些列。
- run/pred-面板-组-计时.npz 为所有前缀的完整评估，含 S3。0、1、2 为分别留出一次，3 为原均值。数组 id 对应原行，legal 为追加 1、2、4 合法位。truth、dn、dt 为增量收益、提交、时间，dt 已含分段修正。字段 方法__k、__y、__sec、__pred、__ch、__new、__fore、__pricing 分别为最终深度、提交、总秒、分数、判断次数、新模块调用、额外特征秒、该方法价格。基础策略无预测分数。非默认定价的动作按自己的价格选择，统一误差与遗憾按 C0 评价。run/oracle-* 为计费上限的逐条收据。run/tail-* 是显式尾和补充对照。
- results/prefix_decisions.csv.gz 为主面板 M0/M1/M5 三次轮换的精简逐前缀视图。单行 rate 只作检查。合并必须用 sum(y) / sum(sec)，不可平均单行 rate。run/calibration-events.csv.gz 保存原价概率诊断。索引可关联 results/stops.csv。
- results/all.csv 用 panel=V3、clock=rotate、scope=both 选主表，mean 是历史均值口径。S1/S2 仅改变指定场景，仍包含全体分母。n、N、miss_total、net_tokens 等总数按三次轮换平均。valid_pct、invalid_pct 以全部前缀为分母，wrong_given_extend 以实际追加为分母。after_error 排除首个错误，waste 包括首错。keep8 等表示真实 L 至少达到该阈值时，实际送验也达到阈值的比例。
- precision、recall 是选择后净收益指标，pair_precision、pair_recall 对应逐动作符号。miss_positive 是未追加轮次放弃的最佳正收益。regret 是相对原价下逐条最优净收益的损失，不能与吞吐最大化的 O5 差距混用。wrong_ms 含空追加轮次的全部新增时间。预算单位为微秒，表 2A 的 bin=-1 为全部，d=0 是当前已错概率。其余 bin=0 到 9 为左闭右开，最后含 1，少于 30 前缀或 8 题标 unstable。小数精度以原始 CSV 为准。
- results/table1_rotate.csv、table2A/B、table3–6、table6_with_reference 为主要表格。table1.csv 的 rep=3 为均值，0–2 为单轮留出。veto.csv 只作额外反事实。tables_3dp/ 是展示用，主目录保留原始精度。figures/ 内为 320 dpi PNG 及文字可选的 PDF。plot_inputs.json 记录每张图读取的 CSV 哈希。

## 核验与边界

verify.py 按文件比对两次完整运行，NPZ 逐成员、gzip 比较解压后内容，排除日志、文档与时间戳。结果见 reproduction.csv。跨架构、BLAS、字体、Torch 或 Matplotlib 版本变化可能造成浮点末位或渲染哈希变化，脚本保留不匹配清单并退出，不能据此直接声称复现成功。checks.csv 记录隔离、真实提交、边界、未来信息扰动及成本检查。结果只适用于现有固定前缀和计时，新增模块收费是代理。未执行自由生成、实卡部署或隐藏状态采集。
