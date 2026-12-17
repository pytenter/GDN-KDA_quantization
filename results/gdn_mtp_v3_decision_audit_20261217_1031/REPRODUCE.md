# 复算和断点说明

## 无 GPU 复算

只需 Python 3.11 以上、NumPy。将脱敏包解压后，在包根目录执行下列命令。脚本先验证清单和输入标识、题数、重复、起点、宽度、选臂、数值及逐轮记录，再在隔离的临时目录从脱敏记录重建所有主要 CSV 并逐格比对原始精度。允许不同数学库导致的 1e−10 误差。不要带 -O 运行。

```bash
python3 -B verify_public.py .
# 如需另存一份重算结果
sandbox=$(mktemp -d)
cp methods.json folds.json speed* old_*.csv.gz P0.json summarize.py report.py "$sandbox/"
python3 -B "$sandbox/summarize.py" "$sandbox"
python3 -B "$sandbox/report.py" "$sandbox"
```

正式结果见 REPORT.md。以 speed32、speed8 开头的原始 CSV 与 CSV.GZ 为输入。*_points 为每次真实分支，*_rounds 为自然逐轮，*_requests 为物理请求，*_chosen 映射到自然 12 个逻辑配置。原题、输出、GPU UUID、主机标识和控制器权重不在包中。输入标识以 folds.json 和冻结哈希为锚，原始 token 只在私有端重新求哈希。分支前缀、页表和状态也只导出哈希。

* natural_pairs、prefix_pairs 使用 A 相对各对照的变化，lo/hi 为百分数。交互项为绝对吞吐差中差。prompt_pairs 按题保存分子分母，时间用秒。
* coverage 区分实际起点、结束、容量不足和同起点复用。availability 在三来源共同有效范围内报告每个位置的题数和起点。自然请求的每次重复用不同卡，原题是最小重采样单元。
* budget_blocks 保留各题、来源、重复的草稿总量和交付、秒数。strict 计数包含两次计时。shiftS 为后验匹配总量，shuffleA 为均匀置换的精确期望。二者均无在线控制器。overhead 代表线上差减查表差，不能当成分类器耗时。
* cost 中 wall 仅用前三次无事件记录。第 4 次只作 GPU 诊断。empty 是空读回，device 执行 GPU 判断后依旧按冻结动作走，plain 是单段，segment 复放分段，online 是真实判断。各变体的时间段相互重叠，不能相加。
* old_*.csv.gz 提供历史分支、请求和工程题查表所需的精简列。本次原始收据与历史分开保存。
* 分段按 before+1 或 after 落段，跨界整轮记入一侧。residual 保留请求时钟与逐轮时钟之差。termination 的 A_cap、S_cap 各为仅一方触顶，any_cap 是并集。decomposition 用两方法的平均时间份额乘题内速度差，另用平均题速乘时间份额差，二项之和等于自然吞吐之差。

## 私有重放

历史固定版本为 0daa458440ec05e6823bcab3e932e925608a8c5d，实验基座为 gdn_mtp_v3_multiref_20261216_2140。必须具备 98 个原部署源文件、该轮封存的高熵题 token、原配置与各轮收据、原有 128 题训练面板及预测器、同版 Qwen3.5-9B 和 SGLang 环境。公开仓库本身不足以重建 GPU 输入。下列命令只供持有原授权材料的人在新目录执行。已经启动的目录直接验收续跑，不能重复初始化。

```bash
# 在实验仓库根目录，用装有历史分析依赖的 Python 运行
id=gdn_mtp_v3_decision_audit_20261217_1031
d="$PWD/deployment_variants/20261217/$id"
w="$PWD/run/$id"
r="$PWD/results/$id"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# 仅新副本初始化
test ! -e "$w/frozen.sha256" || exit 1
mkdir -p "$w/src" "$w/local" "$r"
python3 -B "$d/p0.py"
python3 -B "$d/freeze.py"
python3 -B "$d/old_public.py"
python3 -B "$d/build.py"
cp "$d/PROTOCOL.md" "$r/PROTOCOL.md"
python3 -B "$d/tests.py"
R="$w" python3 -B "$w/src/parity.py"
python3 -B "$d/stage.py"
```

服务器独立目录需包含 frozen.sha256 及其中全部文件、tasks.json、old.json、driver-v2.py、study.py、controller-v2.sha256、panel-v2.sh、run-v2.sh、resume-v2.sh 和 watch.py。沿用原部署的模型、卡号映射及环境脚本，不能用其他 GPU 或不同协议续跑。run.sh 逐卡检查 UUID 与空闲情况。首次启动和续跑都只启动一个调度器。原始执行的第一组资格由 qual.sh 提前启动，continue.sh 等两份退出码后交给第一版调度器。首版回滚短测在读取上级目录的 old.json 时失败，两卡都没有产出任何试验候选。v2 增加 panel 子目录指向同一份输入和任务，保留已封存的资格块。启动器差异见 panel-v2.patch。独立重现用统一入口即可。

```bash
# 在已部署的独立服务器目录
sha256sum -c frozen.sha256 --quiet
sha256sum -c controller-v2.sha256 --quiet
bash resume-v2.sh >>driver.log 2>&1
# 另一个终端只读检查
python3 -B watch.py
```

driver 验收完整块并复核部分块的哈希、阶段及请求。已有非零退出码的块需先查明原因，保留旧日志、失败收据及修复版本，不能删掉失败标记盲重试。SSH 传输仅在本地使用已有连接。SS 由操作者在本地设置为已认证 SSH 命令，不含密码。服务器源目录采用原私有运行名。

```bash
export ID="$id" W="$w"
python3 -B "$d/fetch.py"
bash "$d/sync_logs.sh"
python3 -B "$d/extract.py"
python3 -B "$d/stats_extra.py"
python3 -B "$d/summarize.py" "$r"
python3 -B "$d/report.py" "$r"
python3 -B "$d/finalize.py"
python3 -B "$d/package_results.py"
python3 -B "$d/verify_public.py" "$r"
```
