# Utility-v3 同前缀损失分解与锁定策略

在单独保管的实验归档中，先读 results/report.html（图内嵌）或 results/REPORT.md。公开仓库提供源码和协议。所有结果均为开发数据的同前缀反事实回放。输出按 V3、V4 分面，不可将两者合并计数。

## 便携复算包

在解压缩后的根目录运行。第一条命令只用 Python 标准库核验清单和逐宽度时钟。第二条需要 NumPy，使用冻结动作和训练折成本表重建干预与配对统计，不依赖模型、历史路径或 GPU。结果进入 recalculated/。第三条需要 Matplotlib，从重建结果再画七张图。

```bash
python3 -B code/verify_bundle.py
python3 -B code/rebuild.py
python3 -B code/charts.py
```

便携包保留 15 档提交数与真实时钟、可见统计量、折外预测、冻结动作、训练侧决策表、每步观察与计费记录。CPU 复算只依赖这些中间量。完整原文、模型权重、服务器原始日志和完整 token 序列仍在原始存档。压缩包无需发布到远端。

## 本地项目从原档重建

在原仓库根目录执行。保留原始目录与全部原始收据。run.sh 不设置新 GPU 任务，按 recover → audit → baseline → metrics → robust → account → test_lock → charts → report 运行。脚本默认选用现有 gdn_query_state_reader 实验的 CPU 环境。可指定 PYTHON 为兼容 Python 的绝对路径。

```bash
S=deployment_variants/20261216/gdn_mtp_oracle_lock
export LOCK_RUN="$PWD/run/gdn_mtp_oracle_lock_recheck" LOCK_RESULT="$PWD/results/gdn_mtp_oracle_lock_recheck"
bash "$S/run.sh"
```

本地重建需要 manifest.json 所列的历史 run 档案。首次环境采用 Python 3.12、NumPy 1.26.4、PyTorch 2.9.1、scikit-learn 1.7.2、Matplotlib 3.10.6，CPU 单线程。原始 V3 逐前缀数据在 gdn_mtp_utility_v3/analysis 和 gdn_mtp_cost_aware_extended_20261213T1346Z/results/scan-32。V4 严格表在 gdn_mtp_target_feedback_v4/repriced/analysis，含分叉轮的原始回放在同项目 results/pilot1、pilot2。原始 V2 缓存及费用分别在 gdn_mtp_cost_aware_dual_20261214T0810Z 和 publication_mtp_20261214。实验源码哈希见 sources.csv。

## 关键记录

- data/prefix-keys.csv 记录题号、原始题目哈希、前缀哈希、折号及排除原因。L 为 −1 表示不能使用统一标签。
- data/raw-clocks.csv.gz 按面板、前缀、深度、重复编号保存 N、原始输出数及 wall_ns。data/panel.npz 保留可见特征与各深度时钟。
- data/survival.npy 形状为前缀数 × 14 × 15，第二维索引 m−1，第三维为接受至少 j 枚的概率。data/policy.npz 的动作索引用实际 m，0 列留空。
- data/actions.csv.gz 记录实际 V3 每次判断的可见量、预测、两个可用继续动作的净预测收益、锁定、提交与损失。不可到达的动作留空。D4 使用原风险惩罚后的增益。
- data/counterfactuals.csv.gz 保存 107,370 条前缀 × 策略记录。A2–A5 使用原始判断账单，所以 visits 在截短时可能超过反事实 k，严禁当成实际执行路径。可部署策略均通过动作合法性和单次计费检查。
- results/paired.csv 保存按题 10,000 次重采样和置换检验。主比较共 14 个，其他行不填 Holm。results/sensitivity.csv 的 added 仅用于诊断。V2 的 57 条本机重拟合差异单列。
- 同前缀 T(k) 是原始完整 GPU 推理路径的同步墙钟，附加决策和分段用历史测量值计价。新控制器、理想检测器、异常监控器没有新增在线 GPU 实测。
