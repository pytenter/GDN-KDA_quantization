# GDN MTP Hidden State Probe 复现说明

本目录发布实验源码。以下压缩包命令适用于持有原始实验归档的研究者。原始输入、收据、模型参数、日志和输出文件均单独保管。公开版将设备标识替换为占位符，CPU 校验时根据归档里的 GPU 记录恢复原始协议摘要。

## 从压缩包复算

先解压外层总包，在全新目录解压 source.zip 和 input.zip。看到 CHECKSUMS.txt 后先逐包校验，再解下一包。findings.zip 是已经生成的报告和图表，可在另一个目录解压作对照。fits.zip 保存现成的模型与逐前缀预测，复算时不需解开。原始归档文件另有 SHA256SUMS。推荐用原版本 arm64 Python 3.12.15，固定单线程。不同 BLAS 或 PyTorch 版本可能出现浮点尾差。

```bash
shasum -a 256 -c SHA256SUMS
mkdir scratch && cd scratch
unzip -oq ../source.zip
shasum -a 256 -c CHECKSUMS.txt
unzip -oq ../input.zip
shasum -a 256 -c CHECKSUMS.txt
python3.12 -m venv env
env/bin/python -m pip install -r source/requirements.txt
PYTHON="$PWD/env/bin/python" HP_RUN="$PWD/work" HP_OUT="$PWD/output" bash source/analysis.sh all
```

复算包含原面板 2,852 个前缀的机会分解、新旧轨迹连接、隐藏向量校验、内层 M5 拟合、训练与预测、10,000 次按题自举、控制器开销统计、策略回放及十张图。只读已经冻结的一级折外停止数据和 GPU 收据，不需要重新下载权重或占用显卡。原始大词表 logits 未保存。深度 15 的提议标签与所有完整分支记录在 input/links/records.json。数据源声明在 input/prior/reference.json。

原便携包中的 source.zip 对应实验时的版本。使用本目录的公开代码复算时，先阅读[目录索引](../README.md)，显式指定输入和新的输出路径。在现有工作树执行时，指定解释器并运行部署目录内的 analysis.sh。设置 HP_RUN、HP_INPUT、HP_OUT 可以覆盖默认路径。比较实测分析与干净复算时按顺序向 compare.py 传入原运行、原结果、复算运行和复算结果目录。比较器解开 gzip、npz 容器后核内容，排除时间戳、归档压缩顺序和 PDF 时间戳。

## 重新做 GPU 实验

需要保留上海机器原 Utility V3 部署，包含 SGLang 运行时、目标和草稿权重、原始输入、上一轮历史，以及 15 档旧资料。只可在该卡空闲时运行，必须有标准 4090 并核对设备 UUID。脚本要求新目录。GPU 文件及表格的来源以 execution.json、input/logs 和 input/links/checks.json 为准。

```bash
# 在仓库根目录运行，预先设置 V3_ROOT、DEST、INPUT、GDN_BENCH_PYTHON、
# GDN_ANALYSIS_PATH、CUDA_HOME 和指定卡的 HP_GPU_UUID（含 GPU- 前缀）。
export HP_CODE="$PWD/deployment_variants/20261216/gdn_mtp_hidden_probe"
bash "$HP_CODE/gpu/reproduce.sh"
```

把每次运行的 .exit、.sha256、.hw 及标准输出日志同放在 input/logs。将新生成的 qa、qb、links 复制到全新输入目录替换各自副本。先运行 analysis.sh pilot，再运行 analysis.sh stats。CPU 脚本在 HP_RUN/cost_inputs 生成 P7 控制器参数，复制整个子目录到新实验目录。原始机器采集命令在新建目录下依次运行如下。

```bash
bash src/runprobe.sh qa qualification.json 0
bash src/runprobe.sh qb qualification.json 1
bash src/runcost.sh cost cost_inputs/costplan.json 0 1
```

前两条由 reproduce.sh 完成。第一条使用 plain.py 作为 src/deep_probe.py，第二条切换成采集版 deep_probe.py，二者共享 paired_deep.py。第二条在八题资格检查通过后自动展开 32 题。最后一条只在 CPU 参数完成后独立执行，可用 `bash "$HP_CODE/gpu/cost.sh"`。不要重复运行同一个输出。将 cost 目录与三个进程的 logs 文件放到新的 input 下，然后运行 analysis.sh finish。若服务器环境改变导致旧缓存或 logits 不一致，应重新核对排除记录，不应强行复用旧计时。改变安装目录会使部分 manifest 发生预期差异。

## 数据字典

- 采集原始输入固定在 cases.json，qualification.json 是正确性子集，excluded-plan.json 区分靠近 EOS 或长度上限、题量和位置上限。每题最多 32 个中点分位位置，只根据计划覆盖密度排名。input/prior/data/strict.npz 包含历史 V3 及 V4，仅 V3 行进入分析。三个旧时钟按秒存储。
- input/qb/vectors 里每个文件名都是前缀 SHA256。npy 为 31 × 4096 的 uint16 原始 BF16 位。第 0 行是 HT，第 1 至 15 行是 HD，第 16 至 30 行是 HN。复原方式是 (u.astype(np.uint32)<<16).view(np.float32)。capture.csv 同时索引原始位摘要、文件摘要、资格、排除原因、题号和位置。未落入旧时钟主面板的重采集标签见 new_labels.csv.gz，不用诊断时间估算主吞吐。
- input/qb/prefixes 记录命中的 15 步原生候选、输入位置、物理环、历史页抽样摘要、15 步置信度。teacher-overrides 中的受控历史对齐只发生在恢复旧连续轨迹时，保留真实提议和纠正前后 token。当前决策前不运行当前候选的目标验证。输入数据不是新的自然生成质量评测。
- 输出工作目录下 fit/ 以长度、外折、留出计时编号命名。每个 .pkl 含 M5 及各探针参数，投影和特征另存。只对本机生成可信的 pickle 使用加载器。predictions-*.npz 包含全部合法停止点的 id、m、标签、legal 和 valid 掩码、M5 估值、选择阈值和所有模型的折外输出。每个 out_ 数组依次为 T1、T2、相对 +1/+2/+4/+8、绝对 8/12/15、T4 及 1/2/4 三项 T5。绝对深度控制另见 controlled_depth.csv。predictions.csv.gz 是便于审查的 T1 概率和逐样本标签。risk_predictions.csv.gz 是全路径风险探针。
- table1 至 table6 是六张主表。保留 CSV 全精度供复算，报告显示三位。输入特征同名 H5 是两路各 16 维，H5_32 各 32 维。H8 的打乱仅发生于同侧、同深度、同置信度分箱内，单例不变。另有无条件打乱 Hperm。H9 为独立噪声。负对照只用于诊断。标为 Hsup 的多目标协方差子空间只用训练行。随机投影及 MLP 使用 446、917、2026。
- cost_stats.csv 按长度与深度汇总，cost_pairs.csv 为同前缀 matched 开关差。事件和 CPU 墙钟的边界包含主机调度空泡。分项按重复块平均，单项不可相加。成本探针保留现场提议和目标验证，追加结果旁路读取，未改变实际验收。H2 已在 GPU，真实控制器会另需生成基础特征。R8、R9 沿用同一路径额外成本，属于估算。
- actions.csv.gz 给出三次轮换下的停止深度、提交数、费用、追加后深度和模块触发。policy R0 至 R3 超出单次追加限制，只作冻结参考。R11 以训练折价格给可行追加定价，R12 在所有深度上最大化总提交量除以总时间。受限 Oracle 使用不同价格时与旧 O5 可有少量偏差。

## 审核计时和复算结果

解开 findings.zip 后，results/reproduction.csv 逐文件给出两次独立计算的内容摘要。PDF 只检查生成与完整性。嵌入离线报告的 PNG 和 HTML 文件按原字节核对。results/artifacts.csv 按 source、results、run/input、run/fit、run/cost_inputs 记账。展开时 input.zip 的根目录为 input，fits.zip 的根目录为 run。

表 6 中 parameters_per_output 是单个线性输出参数量，action_parameters 是该策略决策所需输出的系数数。measured_linear_parameters 和 measured_mlp_parameters 是实际 CUDA Graph 调用的完整分类器参数量。预先常驻的特征、投影参数和峰值分配另列。主表按每个可追加位置付费，未因选了停止而豁免费用。
