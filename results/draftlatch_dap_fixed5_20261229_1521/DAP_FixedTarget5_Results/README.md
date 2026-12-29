# DraftLatch DAP · 固定五枚接受目标

本包只包含 CPU 复算代码、脱敏统计、质量核验记录和图表。主分析为 P1，replication_p01 为同题复核。两批不可合并。模型与每个输入档分别计算，统计单位是请求。未打包单轮标签、置信度向量、题面、生成文本、模型或预测头。

## 从脱敏包独立复核

在解压后的 DAP_FixedTarget5_Results 目录运行。建议 Python 3.11、NumPy 2.3.5。复算只使用标准库和 NumPy，离线执行。Linux 可用 sha256sum，macOS 可用 shasum -a 256。

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c CHECKSUMS.sha256
python3 -B recompute.py
python3 -B analysis.py --selftest
```

recompute.py 独立于 analysis.py。它核对发布文件校验和、两批覆盖数、跨批摘要、按题指标、汇总指标、变化方向、所有相邻与首末差值和配对区间。它不恢复单轮数据或重新评估模型。重复抽样使用 PCG64(446)，每格重新起同一随机流，按匿名题号排序，再按卡号和熵，或仅按熵，对每层的完整请求作多项分布有放回抽样。两批点估计与四个摘要一致，分层方式不同使区间略有区别。

- data_inventory.csv 汇总两批文件。validation.json 记录 P1 的来源与数值核验，第二份在 replication_p01/。其中 reference_function_equal 和 r2_matched 为真表示直接调用了已核验的原函数或直接核对了 r2。P0-1 没有重复传入这两项，其冻结配置仍按同一组固定摘要强制核验。
- auroc.csv、brier.csv 为主表。reachable_depth4.csv 的两个指标都限于能走到第四次判断的轮次。bootstrap.csv 包含两类样本、四个差值区间及有效抽样数。delta14、delta12、delta23、delta34 都按正值表示改善，AUROC 用后一步减前一步，Brier 反向。per_prompt.csv 的 prompt 为匿名代号，card 仅为分层编号。D01–D32 按历史发布代码的排序定义。单类别请求的 AUROC 记作 NA，本数据未出现。
- sufficient.csv 给出按题和观测深度汇总的可复算统计量。在每个模型、输入、子集和 m 内，行按该组的 16 个匿名代号排序。U2_01 至 U2_16 的列序与行序相同。元素 U2[i,j] 等于题 i 正例分数严格高于题 j 负例分数的配对数乘 2，再加并列数。SSE 为该题概率平方误差的和。对题目重数向量 w，AUROC = (wᵀ U2 w) / (2 × (wᵀ positive) × (wᵀ negative))，Brier = (wᵀ SSE) / (wᵀ N)。每个样本的所有轮次共同移动，避免把轮次当成独立样本。

## 在授权私有环境从历史记录重算

仅有脱敏包时运行上一节即可。下列命令需要原始数据，指定已有 P1、P0-1、r2 根目录和原 P1 工具包路径。输出目录必须尚不存在，且在历史运行目录以外。源数据只读。此脚本固定核验历史题单、配置、归档及其他摘要。原 P1 包中的 predictor.py 经 SHA-256 匹配后仅提取 scale、sigmoid 和 infer，未调用拟合函数。scores.csv.gz 默认从 P1 解压结果目录读取，必要时可用 --scores 指定相同哈希的发布文件。

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B analysis.py --selftest
python3 -B analysis.py --source P1 --run "$P1_RUN" --r2 "$R2_RUN" \
  --predictor "$P1_KIT/predictor.py" --out fixed_from_p1
python3 -B analysis.py --source P0-1 --run "$P01_RUN" --out fixed_from_p01
```

两端分别生成独立结果。当前归档将 P1 的 CSV 和验证记录置于根目录，P0-1 的置于 replication_p01。根目录 data_inventory.csv 在 P1 清单后追加 P0-1 的两条清单，批次仍一一标明。P1 发布对照文件来自 GDN-KDA_quantization 的 adff779 快照，路径为 results/gdn_tau40_pred_cost_20261225_091236/TAU40_P1_Results/scores.csv.gz。公开对照的预测位置为 m+2，只有 m=3 与本次固定五枚标签相同。

## 图表与论文使用

建议在副本中重建图表，避免覆盖已校验文件。tables.py 按这批已核验数据生成摘要、中文报告及英文 LaTeX 表，叙述和核验锚点专属于本次实验。figure.py 使用 Matplotlib 3.10.6，导出矢量 PDF 和 420 dpi PNG，本次绘图环境为 Python 3.12 和 NumPy 1.26。字体为 DejaVu Sans。LaTeX 需 booktabs，正文中插入 `\input{table_dap_dynamic.tex}`，编号交由主文档决定。三线表已用双栏 article 测试编译两次。不同环境重绘可能改变文件字节摘要。

```bash
python3 -B tables.py
python3 -B figure.py
```

完整科学结论和局限见 REPORT.zh.md。图表使用三位小数，m=3 校验记录另保留六位，CSV 指标保留十二位小数。
