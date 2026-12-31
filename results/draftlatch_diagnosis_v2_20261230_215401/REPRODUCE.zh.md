# 复算与受控重跑

## 无私有数据

进入本包解压根目录，使用 Python 3.10 或更新版本即可。建议 Python 3.11+。脚本使用标准库，不启动 GPU，不访问网络，不修改压缩包。

```bash
python3 -B tools/recompute.py
```

脚本先验所有文件 SHA-256。随后重算三批 AR 配对子集、历史相对收益分解和盈亏平衡预算。从 raw 的分包、逐轮及主机与 GPU 记录重算 stats 的表格，另起临时目录生成可视化并比对。每个请求的分包时间相对请求起点，CUDA 时间相对该请求的对时原点。不要把两种相对时间当成全局时钟。可以用浏览器直接打开 timeline.html，按模型、输入、轮号切换。离线可用。查看临界区时，用第三个缩放档分辨读回耗时。图中“准备验证”是主机控制返回至调用验证图包装器之间的区间，包含元数据准备。目标图起点是 GPU 进入 replay 外围事件的时点，非逐内核起点。

## 对照资料

- `workloads.csv` 按历史批次、模型、负载和方法给出吞吐、输入输出、平均 k、N、轮时、每千输出调用数。`macro.csv` 按相同分卡几何汇总。`decomposition.csv`、`ar_log.csv` 与 `history_checks/` 保存两种替换顺序平均和普通解码的对数分解。`trajectory.csv` 核对全部匹配轮。`fixed_cost.csv` 是各批次 READ 减 LOCK 的总时间差除以验证轮数，prior/extra_decision.csv 按原研究每格的统计另列。
- `ar_request_pairs.csv` 只有匿名配对号和统计量，same_input、same_output 等为历史材料在私有环境内完成的逐项检查。`ar_packets.csv` 是流包到达间隔，不能当作 GPU 图时长。`archive_check.json` 记录 SH 与 PC 的原始核验。`prior/` 是已发布诊断里的相关证据。
- `raw/requests.csv` 为新测每次请求，编号与 panel.csv 的数据行从 1 起对应。A 是原 single104，B、C、D 只修改末枚后的执行，Step 是新 stepwise。rep=0 仅用于插桩。其余三遍全纳入。AR 为独立进程先执行，投机在同一个引擎内交错，三种主路径每题每遍轮换。AR 与投机未逐次交错，引擎、频率及运行先后存在混杂。额外对照三遍轮换插入，六种方法每题无法覆盖所有排列。`raw/rounds.csv.gz` 的 decisions 只统计影响动作的原判断，D 的额外标量和 C 的事件在时间线中另计，不计为控制器动作。实际触发次数见 stats/pair_cost.csv 的 added。
- `raw/time.jsonl.gz` 的 times 依次为事件名、CPU 记录开始和结束、映射后的 GPU 时间、请求进程内流编号，单位 μs。reads 是 CPU 进入和返回区间。标量可用以预测图完成作最早界、主机得到结果作最晚界，无法直测 PCIe DMA 完成时刻。cal 是首尾标定括号宽度和校正比例。每端采集 20 组并取最窄括号。GPU 事件跨度可能包含主机尚未提交的空隙。嵌套区间不可相加。
- `stats/actual.csv` 分每遍和三遍汇总。base 是 12 个输入，experiment 是四路对应的 5 个输入。解码从首包后开始。MT 两轮绑定。按任务比较时先合并交付和总时间。`stats/new_macro.csv` 按四基准几何等权。`stats/pair_cost.csv` 的 pool 为按总轮次或触发次数归一，`stats/weighted_cost.csv` 是按任务权重对各档耗时差的算术平均，二者不要混用。A、B、C、D 的差分在相同交付和轮数上做。
- `stats/by_depth.csv` 只含无探针的轮次。`stats/segments_us.csv` 和 `per_1k.csv` 含诊断遍。verify_graph 是目标图，accept_commit 是图后到目标调用返回的合并区间，涵盖采样和接受等工作，不能把它称为所有 Replay 提交成本。extend_incl 包含 extend_graph。每千 token 的时间使用阶段总微秒除以总交付数，结果数值单位为 ms/千枚。`stats/continuations.csv` 的 decision_to_mtp 涵盖真继续边从预测图完成到下一草稿图开始，排除停止和确定性补齐。单项机会估计不等于优化实测。
- `stats/common_positions.csv` 仅对齐同题同卡输出位置，不能据此声称 A 与 SVIP 的所有中间状态、候选相同。A–D 另外在 rep=0 逐条比较实际候选链，在无探针遍比较完整动作和交付，不插入候选复制。

## 仅在原授权机复现

公开启动模板从私有环境读取 DL_PORT。以下命令依赖私有原件，不包含任何访问方式。不得用此流程覆盖旧目录。重新测量不属于公开复算。

```bash
# 历史数据，PUB 指向已核验的实验仓库快照，OUT 已含论文版 ablation_by_workload.csv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B src/history.py "$PUB" "$OUT"
# 旧归档机的 ORR、PC 为各批次私有根目录
python3 -B tools/old_archive.py > "$OUT/archive_check.json"
# DL20556 原始运行根目录内用绝对脚本路径运行，输出仅在受控区暂存
python3 -B "$TOOLS/new_archive.py" > "$PRIVATE/new_matches.jsonl"
# 参数依次为 SH 与本地 P0-C 的公开结果目录、DL20556 公开结果目录、私有摘要缓存、输出目录
python3 -B "$TOOLS/ar_extra.py" "$OLD_PUBLIC" "$PC_PUBLIC" "$ROW" "$PRIVATE/new_matches.jsonl" "$OUT"
```

公开副本的 src 与 fix 使用外部端口变量及本机回环名称。原件与公开版本的对应摘要见 PUBLICATION.json。src/engine.sh 需要已审核过的原环境。校验 site 与两个既有 engine.sha256，要求两卡型号、原物理绑定均匹配且可用。先用 src/freeze.py 从 ROW 中独立核对 panel.csv 和 SHA。stage.py 会拒绝覆盖旧封存目录。实际任务先用原始驱动，首题后重验时修正了预热筛选。下列干净复现入口从一开始使用修正后的检查器，执行路径不变。

```bash
set -euo pipefail
umask 077
export SITE_FILE="$PRIVATE/site.env"
mkdir "$FRESH"
cp -R src fix tools "$FRESH/"
cd "$FRESH"
bash src/start.sh setup
for g in 0 1; do
  tmux new-session -d -s "diag_${g}_$$" "cd '$FRESH' && umask 077 && export SITE_FILE='$SITE_FILE'; bash fix/start_fix.sh $g >check$g.log 2>&1; echo \\$? >checkrc$g"
done
# 独立复现时创建空的 coord 日志占位，原始批次使用真实 coord0/1.log
touch coord0.log coord1.log
# 等待 checkrc1=0 且 GPU1 空闲后，单条图内探针
bash tools/one.sh component
# 组件探针已退出且 GPU 1 仍空闲，同条输入仅插入主机读时，独立核对 AR
bash tools/ar.sh meta
# 等待两侧成功退出后检查原始请求，输出目录必须不存在
python3 -B tools/export.py public
```

现场 checkrc 只代表驱动状态，仍须复核 public/attestation.json、stages.csv 及两条独立探针的 proof.json。导出器拒绝不完整面板。原始 READ、Event 和正式计时都不互相填补。图内探针只在独立副本运行，所得数据不得并入自然计时。历史不确定性及原脚本入口见 `results/draftlatch_svip_diagnostics_20261230` 下三个子目录。修改后的部署仅保留脱敏 diff 和生成脚本。

## 补充材料

- tools/sensitivity.py 将重复计时绑定在同一题，计算删一题和单遍范围。额外核对四路同轮执行尺寸以及 k=15 对照中的实际读回次数。AR 的 GPU 进度取上一轮采样结束时间和下一轮图开始时间两端。空列表示没有此操作。
- components/ 下为独立草稿图内事件，ar_probe/ 下为同一个 4B 开发输入的 AR 元数据探针。前者在图内插入事件，后者在隔离进程内按原模块文件摘要校验源代码，在原语句前后插入 perf_counter_ns。没有改共享安装。两条探针都先核实原引擎及同卡同题的逐 token 和结束原因，不计吞吐。
- tools/tables.py、tools/figure.py、tools/view.py 分别生成中文实测分表、静态同轮示意和交互时间线。tools/recompute.py 包含校验和、归档结果复算、报告分表比对与两条探针文件校验。时间线查看器使用本地浏览器即可，不依赖外网。可用 python3 -B tools/check_html.py timeline.html | node 检查页面模式与下标。
- 静态图取各模型输入 05 第一次出现 k=3 的配对轮，以实际末枚完成对齐。同模型四条轨迹相同，两模型的轮号和交付量可以不同。没有用耗时挑例。MT 表格中四路的代表输入仅含该题首轮，主方法的四基准汇总包含首轮和第二轮。
- 历史复算对公开汇总数字和匿名配对进行核对。原模型、原始 token、题面、服务日志、权重和私有部署需要在原始授权机查验，公开包不具备重新还原输出序列的能力。原始输入与候选相等性以授权机导出时的逐项断言为依据。
