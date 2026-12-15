# 成本感知 MTP 的双卡在线实验

[12 月 15 日结果](../../../../results/gdn_mtp_cost_aware_extended/final_20261215/README.md) · [共同运行环境和上游实现](../README.md) · [实际运行和发布代码的 SHA-256](sources.json)

两张普通 RTX 4090 各跑一个 TP1、batch 1 实例。第一轮由 GPU 1 负责，第二轮由 GPU 0 负责。第三轮在两个输入长度内分别按题号加盐哈希排序，前 24 道交给 GPU 0，剩余 40 道交给 GPU 1。同一题、同一轮的全部方法和两个深度上限均在同一卡上运行。

- [生成和计时](next/online_extended.py)保留实际运行文件。上限 7 用 16 槽，15 用 32 槽。两档复用 16 槽的普通解码。方法列表由各档开发集控制器决定。
- [设备和题单绑定](next/dualbind.py)核对实际设备、控制器和运行参数。[调度](deploy.py)检查 12 个正式阶段和 9,408 条唯一请求。资格检查单列。
- [阶段检查和统计](next/audit_extended.py)与[跨卡核验](verify_dual.py)按题号、输入哈希和轮次对齐。首次汇总把每个长度的配对数写成了两个长度的总数，导致收据齐全后汇总中止。[修正差异](group-check.patch)只涉及汇总。发布的检查脚本已包含修正。
- [后处理](post.sh)生成分卡结果、单独的预测器计时和[中文报告](dual_report.py)。原始启动中 GPU 1 的首个正式阶段由上一版单卡队列完成，见 [12 月 14 日实现](../next/online_extended.py)。其余阶段按运行清单中的源码哈希区分。发布脚本从空的新队列启动，省去接管旧进程的步骤。双卡启动器和锁路径已作可移植调整。

## 复算公开结果

在仓库根目录运行。两条命令仅使用 Python 3.10 及以上版本的标准库，不启动 GPU。

~~~bash
FINAL=results/gdn_mtp_cost_aware_extended/final_20261215
python3 -B "$FINAL/verify.py"
python3 -B "$FINAL/oracle.py"
~~~

## 从原始归档复跑

需要两张空闲的普通 RTX 4090、Linux、原模型与数据归档。先按[父目录说明](../README.md)在空目录组装运行树，完成输入冻结、深度扫描、旧版消融与历史敏感性分析。EXT_GPU_UUID 设为物理 GPU 1 的 UUID。保留已完成的 V1 原始记录、SGLang 扩展环境和模型文件。到父目录的单卡在线队列命令前停下。以下命令在已准备好的 RUN 下继续，SRC 指向上述父目录的绝对路径。

~~~bash
cd "$RUN"
export EXT_GPU_UUID="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
export MOTIVATION_GPU="$EXT_GPU_UUID"
export GDN_BENCH_PYTHON="${GDN_BENCH_PYTHON:?path to the qualified Python}"
export EARLY_RUN="${EARLY_RUN:?path to the prior run archive}"
export GDN_ANALYSIS_PATH="${GDN_ANALYSIS_PATH:-$RUN/analysis-libs}"
# 仅执行父队列中准备控制器、交叉回放、资格检查和冻结的部分。
grep -qx 'for rep in 0 1 2; do' next/pipeline.sh
sed '/^for rep in 0 1 2; do/,$d' next/pipeline.sh > next/prepare_only.sh
bash next/prepare_only.sh
bash "$SRC/dual/prepare.sh" "$RUN"
bash "$SRC/dual/run.sh" "$RUN"
~~~

[准备脚本](prepare.sh)只创建一次 dual 子目录。已准备好的目录可从最后一条命令继续，已完成的阶段会先复核。[两卡入口](run.sh)等待两个[执行队列](lane.sh)退出后运行后处理，报告写到 dual/aggregate。归档中的逐题原始输出供核对分叉和恢复研究轨迹，公开版只保留长度、哈希、指标和分叉位置。
