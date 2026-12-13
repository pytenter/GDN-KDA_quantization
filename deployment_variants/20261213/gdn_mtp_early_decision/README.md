# 原生 MTP 早期信息与决策时机

Qwen3.5-9B 和其原生 MTP 采用同一 checkpoint，revision 为 c202236235762e1c871ad0ccb60c8ee5ba337b9a。主实验使用上海普通 GeForce RTX 4090 的同一物理卡，TP1、batch 1、BF16 KV、FP32 ReplaySSM 16 槽。目标验证和草稿延伸采用 32 路分组 Split-KV，完整上下文。软件、实际 argv 和内核路径由各阶段收据记录。

SPEED-Bench v1.1 的 revision 为 fa4e669bee2a4393c56aa8ed05a7c667897f9590。每个长度有 64 道开发题、4 道历史复核题、16 道前次测试题改作复核，以及 64 道全新题。新题按题号的冻结哈希顺序取前 32 道作在线主面板，其余 32 道作确认面板。保存各题渲染提示、输入 token 哈希、题号与具体输入长度。生成使用贪心、自然 EOS、关闭思考和 4,096 个输出 token 上限。

## 实验口径

- 从真实 k=3 连续轨迹恢复同一段文本及状态，逐道校验前缀哈希。补采时额外执行原生 k=7 的草稿路径，读当前候选的概率、词表熵、分差和 MTP LM head 的输入。候选分支完成后恢复草稿 KV。复用已校验的 k=3–7 三次计时，独立新题重新做同前缀配对。
- 使用相同前缀、候选严格嵌套、重复稳定、提交量单调、与统一宽度目标的判定相同的样本。EOS、长度边界和候选不一致单列。连续接受、给定前序通过时的条件接受，以及增加深度是否多提交一个 token 分开记录。
- 四折均按题分组。三个训练种子是 446、953、2145。线上使用预先指定的 446 号参数，三个种子的预测指标全保存。观察充分性的描述阈值是达到当前相同标签范围内 95% 的 BCE 点估计改善，同时给出完整区间。
- 单次策略在开发集固定检查点。固定间隔、不确定性和成本感知策略在能看到的草稿上作决定。成本感知方法在开发轨迹拟合有限时域的继续价值，在测试时访问已观察的草稿。新题用于独立评价。
- 正式在线每张卡只有一个请求。每题的各投机方法随机交错，AR 与投机引擎在重复轮之间交替启动。预热排除。吞吐用真实提交的 token 和解码秒数计算。配对固定题号及重复轮。独立诊断保存 CUDA event 和实际读取等待，使用 Nsight 核对执行时间线。正式测速路径保留真实推理成本。
- 短深度与 W32 扩展从开发前缀中抽样。W32 按已归档 token 回放，保存实际发生的教师强制干预。槽容量不够的前缀登记原因。同一槽数的深度曲线及同深度的 W16/W32 吞吐分别比较。

## 重跑

运行目录是 run/gdn_mtp_early_decision_20261213T0734Z。下列命令在有同一个模型、冻结输入、运行环境和旧原始轨迹的服务器目录中执行。实际 GPU UUID 见 split.json。服务器目录保留此前核验的 SGLang overlay 和模型、本轮输入，以及 previous 与历史配对分支引用。

运行目录的 `source/sealed/` 保存正式队列启动时的源码。把这些文件放在服务器运行目录的 `source/` 下，可用 `sha256sum -c ops/formal-source.sha256` 核对。`source/qualified/` 保存复用的后端代码，`source/study/` 保存本轮分析和恢复代码。

~~~bash
export MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU}
bash source/collect_gpu.sh qual revisit
bash source/run_online.sh qualify
bash source/run_online.sh overhead
# 本地拟合并发布 decision.json 和对应 SHA 清单后执行
bash source/run_experiment.sh
~~~

深度扫描的首个尝试保留在失败归档。复跑时将 `source/study/deep_probe.py` 的修复版放在 `source/repair/deep_probe.py`，核对 `ops/depth-repair-source.sha256`。随后运行 `bash source/repair_depth_after_formal.sh` 补齐未通过的深度阶段。恢复版以设备实际提交的 token 构造前缀，并按 8K、32K 各自选 6 道开发题。已通过的正式阶段可以直接复用。

本地原始记录齐全后可复算。RUN 指本轮运行目录，PREVIOUS 指 gdn_query_state_reader_20261213T0556Z，DENSE 指 gdn_state_aware_mtp_20261213。使用上一轮分析虚拟环境，其中有 NumPy、PyTorch、SciPy、scikit-learn 和 Matplotlib。

~~~bash
python fit_early.py fit "$RUN" "$PREVIOUS" "$DENSE"
python policy_early.py fit "$RUN" "$PREVIOUS" "$DENSE"
python fit_early.py evaluate "$RUN" "$PREVIOUS" "$DENSE"
python policy_early.py evaluate "$RUN" "$PREVIOUS" "$DENSE"
python statistics_early.py "$RUN" "$PREVIOUS" "$DENSE"
python summarize_depth.py "$RUN"
python summarize_online.py "$RUN" --complete
python summarize_trace.py "$RUN"
python report_early.py "$RUN"
python plot_early.py "$RUN"
~~~

## 原始记录

- results/revisit 与 results/test 保留逐题收据、前缀概率和各分支原始输出与计时。fit 保留冻结权重和开发集留出折预测。analysis/per-prefix-predictions.csv.gz 保存独立前缀的预测值。
- results/qualify 保留固定 A–H 轨迹、验证位置、已接受前缀和换深度审计。results/overhead 记录干净的重复时间与真实标量读取。results/timeline 是独立探针运行。
- results/online- 与 results/ar- 开头的目录保存各在线批次。analysis/timing.csv 与 analysis/online-paired.csv 包含逐次数据、相同输出子集及分叉位置。
- analysis/REPORT.md 汇总八张表。analysis/figures 保存 PDF 与高清 PNG。ops 下的首因、退出码和校验清单用于断点恢复。
