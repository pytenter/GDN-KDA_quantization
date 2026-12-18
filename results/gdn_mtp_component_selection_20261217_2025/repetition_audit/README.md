# C9-11 重复率及数值分叉复核

[审计报告](AUDIT.md) · [原始主表](../REPORT.md) · [短程配对](rep2_contrast.csv) · [自然结束复验](rep3_cases.csv) · [私有环境复现实验的源码](../../../deployment_variants/20261217/gdn_mtp_component_selection_20261217_2025/repetition_audit/README.md)

在本目录运行 `python3 -B verify_audit.py`。需要 Python 3.12 和 NumPy。程序会读取上一级的脱敏记录，重建不同验证宽度的配对数量和冲突数，对账两卡逐题重复率、已交付 token 数、轮数、时间、配对重采样区间和精度开关复验。输出的 speed8、speed32 各有两个数，分别代表 C9-11 减去 S+1 的原长度和同题较短长度重复率差，单位为百分点。

- `output.csv` 是按题和方法抽取的输出统计。dup4、dup16、dup64 以 0–1 计，overview 中转换为百分数。prior_run 是通过重复 16 元组向后延伸找到的连续匹配长度下界。允许重叠。
- `boundary.csv` 的宽度包括一个目标位置。判定只看双方共有的提交部分，长度不同本身不计冲突。多个方法对可以共用同一个起点。
- `rep1` 对应原精度短程回放，`rep2` 为只调整目标验证精度后的短程回放，`rep3` 为四道异常样本的自然停止诊断。`rep_mm1` 为脱离投机执行的单层矩阵乘法。命中和重复诊断不代表新一轮吞吐结果。graphs.json 中 adaptive_controller=false 表示没有启用引擎内置的自适应控制器。这里使用项目的分段提案与独立决策逻辑。
- `runtime.sha256` 是实际 SGLang 源文件指纹，路径相对运行时源码。公开记录只含题号、哈希、数值和少量分叉位置的 token ID。公开脚本不能由哈希还原原文，等长截取、长重复轮的原始标签及 GPU 状态对照复现需要私有记录。
