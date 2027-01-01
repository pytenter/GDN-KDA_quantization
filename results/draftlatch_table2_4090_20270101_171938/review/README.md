# DL1536 复核与论文候选

先看 review/REPORT.zh.md 或 review/Table2.pdf。Table2.tex 和 ablation.tex 可分别插入支持 booktabs 的论文表格和正文，双栏论文使用跨栏表。preview.tex 是独立的单页预览，不依赖论文项目。没有修改论文或旧实验。

received/DL1536_Results.zip 为服务器原始脱敏结果包，保留了原校验清单与二位小数的源表。review 下三位小数版直接读取同一份浮点 CSV，所有结论包括区间跨零的结果都保留。原始推理回执与完整日志留在授权环境。公开结果只能复算统计、核对已导出标志，逐 token 的原始数据核验已在服务器单独完成。

使用 Python 3.11+ 与 NumPy 2.3.5，在解压后的根目录运行

```bash
set -eu
sha256sum -c SHA256SUMS
(cd received && sha256sum -c DL1536_Results.zip.sha256)
# 以下解包操作仅在尚未解压收到的 ZIP 时执行
test -d received/DL1536_Results || python3 -B -m zipfile -e received/DL1536_Results.zip received
(cd received/DL1536_Results && sha256sum -c SHA256SUMS && python3 -B verify.py)
python3 -B review/paired_metrics.py received/DL1536_Results
```

intervals.csv 给出完整的解码、端到端及其他指标区间，单位均为 %。540 个点估计和 90 个解码区间逐一比对。按题分层配对，MT 两轮绑定，两个模型分别估计。对照名称中的分子相对分母计算变化。区间为逐项 95% 区间，没有对多项比较做校正。

check_prior.py 可选。参数是已有 GDN-KDA_quantization 本地 Git 仓库路径，需已保留提交 6fe1c59。只读校验历史来源，生成 historical_table.csv。已附该表与 prior_audit.txt，无需联网或 GPU 即可复算本轮结果。仅运行预览时，在 review 目录用 pdflatex -no-shell-escape -halt-on-error preview.tex 编译两遍。
