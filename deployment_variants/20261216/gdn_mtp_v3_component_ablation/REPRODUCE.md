# 复算与在线准备

项目根目录下的三个独立位置如下。

- 代码在 deployment_variants/20261216/gdn_mtp_v3_component_ablation/
- CPU 原始输入、模型、折外预测与逐策略动作在 run/gdn_mtp_v3_component_ablation_20261216/
- 报告和表格在 results/gdn_mtp_v3_component_ablation_20261216/

## 一键复核和全量重算

Python 3.12。命令从项目根目录执行。先进入代码目录，使用独立虚拟环境。脚本不启动 GPU，原始归档不被写入。运行包解压后也可从其根目录执行。完整重算将写入当前这份新研究目录，若需并行复核可用 ABL_RUN、ABL_INPUT、ABL_RESULTS 三个绝对路径指定独立位置。不要跨代码版本复用模型缓存。

~~~bash
cd deployment_variants/20261216/gdn_mtp_v3_component_ablation
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh
~~~

已有整套原始账本时，执行以下快速检查。检查控制器和原始输入的 SHA、费用、分段差、合法动作、实际提交、吞吐、配对表项目数及关键值。轻量复算包首次解压后需先运行完整命令生成模型、路径及矩阵，再用 verify。

~~~bash
bash run.sh verify
~~~

原工作区可直接使用已核验环境，命令从项目根开始。

~~~bash
export P="$PWD/run/gdn_query_state_reader_20261213T0556Z/.analysis-env/bin/python"
cd deployment_variants/20261216/gdn_mtp_v3_component_ablation
bash run.sh verify
~~~

### 原始输入

input/SHA256SUMS 对应下列归档的副本和提取值。prep.py 在需要重建输入时才使用。设置 PUB 为带有 final_20261216 目录的本地发布检出根目录后执行 bash run.sh prepare。已准备 input 时无需再次提取。

- run/gdn_mtp_utility_v3 的 src、analysis/dev.npz、analysis/sweep-*.csv、analysis/bench.csv、fit/logit-F1 与 logit-F12 的 o0–o3、fit/final-controller.json、results/cost1/costs、panel。
- run/gdn_mtp_stop_value_20261216/data 下的 strict、prior、initial、各折参数。只取严格 V3 头 2,852 行并断言身份。
- run/gdn_mtp_cost_aware_extended_20261213T1346Z/results/detail-32 的真实提案与验证分项，run/publication_mtp_20261214/current/results/probe-15/costs 的硬件参考值。
- results/gdn_mtp_oracle_lock_20261216/P0.csv 只作历史误差核对。发布检出 results/gdn_mtp_utility_v3/final_20261216/requests.csv、performance.csv、prompts.json、manifest.json 仅用于历史复核和独立性审查。
- 完整工作区的 panel.py 读取先前存档的两份 throughput parquet 和 Qwen tokenizer，复测旧输入哈希，再排除历史题。轻量包不内附这些题目和权重，直接读取已生成的独立性审查和 CPU 动作校验。

### 复算顺序与字段

1. p0.py 从存档代码抽取原函数，重新执行分折冻结推理、D1–D4 训练和历史时钟核对。first.py 按原 Logistic 训练函数生成模型。模型文件中的整数掩码 b 的第 f 位表示训练含原折 f。oof 文件缓存所有可预测行，只有训练掩码外的索引作为 held-out 使用。正式训练特征来自去掉当前折的缓存。
2. shortlist.py、matrix.py、localcv.py、transfer.py、supplement.py 顺序产生全部策略、筛选排名、按档独立选型、源档迁移和扩展敏感性。localcv 与 transfer 是 P9 的最终覆盖步骤。各阶段仅覆盖本轮独立目录。statistics_v3.py 按题重采样。assemble.py 输出三位小数主表，后续使用全精度 matrix 和 NPZ 进行复算。figures.py 生成英文论文图和分页表，report.py 生成中文报告。报告中的结论文字对应该冻结归档，变更协议应重新解释数据。
3. panel-1 中每个 P阶段_方法.npz 对应三钟均值结果，panel0、panel1、panel2 为留出时钟索引。i 对应 input/strict.npz 的行。path 的第 m 列为第 m 枚后执行的动作，正 k 为锁定，负 b 为继续，0 未访问。k 是最终提议数，实际接受 min(L,k)，n 是提交，ctrl 是检查时间，seg 是额外切分时间，t 为已加两者的总秒数。除 C0 外，各个非零动作对应一次回读。m=15 不再判断。models 保存仅限本地可信读取的 pickle，paths 为内层折和候选复用的路径，rules 与 ranking、local_choices 和 transfer_choices 可追溯各外折选择。P0 baseline.npz 的列为 k、N、总时间、路径向量。V2、SVIP、DLoop 的旧行只有 k、费用和次数可复核。
4. 验证以原始面板为单位。全量统计的 4,106,880 包含同题多策略、换钟和重复出现的基准。禁止以此数目估计独立样本方差。原始档案体积主要来自各训练掩码的预测。轻量包可在 CPU 重新生成。

## 未来 GPU 测试

本轮只准备代码。需要原 V3 完整服务器部署、经原项目验证的 Python/SGLang/CUDA 环境、原 Qwen 权重。使用 run 目录下的 gpu 子目录。export.py 导出按开发集全量重训的 A、B 和原版 V3，stage.py 基于原 online3、dispatch3、v3_segments、paired_deep 生成独立副本。stage.py 对源文本替换次数有断言。单头 A 只计算选中 logit 对应的归一化概率，使用专用 sum_exp 与 finish，单个控制图无继续头、无二次回读。跨策略共享的引擎仍需保留其他方法的图，不能用其峰值声称单独部署节约显存。设备编译与运行须在下一阶段验证。

在服务器上先激活原有 V3 推理环境和其 CUDA 工具链，设置 V3_ROOT 与 V3_PYTHON 为原部署根目录和解释器绝对路径。原部署必须保留 inputs、input-tokens.json、revisit.json、models、runtime。把本次单独生成的 gpu 目录放到原部署以外的可写目录。以下为之后人工启动命令，目前均未执行。

~~~bash
cd "$NEW_GPU_DIR"
export V3_PYTHON="$(command -v python)"
bash gpu.sh 0 qualify 0 pilot
bash gpu.sh 1 qualify 0 pilot
# 开发题工程验证。两张卡分别执行，避免同卡重叠
for mode in fork natural stress; do
  for rep in 0 1 2; do
    if [ "$mode" = fork ] && [ "$rep" != 0 ]; then continue; fi
    bash gpu.sh 0 "$mode" "$rep" pilot &
    a=$!
    bash gpu.sh 1 "$mode" "$rep" pilot &
    b=$!
    wait "$a" && wait "$b" || exit 1
  done
done
python analyze.py out/pilot
~~~

fork 在每个实测前缀内部交错三遍。资格测试沿用原部署 fixed/force 路径并校验分段特征、状态、logits 及 CPU 动作。若不通过，不能启动正式计时。pilot 是旧开发题，不是独立实验。只有引入新的、预先冻结、独立来源题单后，才将上述循环的 pilot 改成 panel。check_panel.py 检查 ID、token 哈希、原文哈希、长度、两卡分片和重叠，当前 panel 会因缺少 8K 新题而停止。不能通过删除检查绕过样本独立性。每个新提示须在 panel/new-test.json 留下 prompt_id、text_sha256、input_sha256、group、key、prompt_tokens、role=test，panel/input-tokens.json 按 key 给出 input_ids 与哈希，tasks.json 用设备号和重复号指定键列表。还需保留数据集来源和独立评估预注册记录。

用 analyze.py 汇总原始收据。可选第二参为按 rid 映射到外部判题分数的 JSON。输出 requests、pairs、forks 和 summary CSV。无标签保留质量缺失，输出一致率不等于准确率。按完整收据另查各方法每题三遍均齐、无跨卡配对、无未解释分叉、两档单侧下界与任务质量，再判定非劣。样本量、题单、性能判定见 REPORT.md 第 12 节。
