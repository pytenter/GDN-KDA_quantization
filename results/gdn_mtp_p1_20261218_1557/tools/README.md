# GDN P1 结果复算

在本轮结果目录运行下列命令。复算使用 Python 3.11 或更高版本、NumPy 和 Matplotlib。本地复验使用 Python 3.12、NumPy 1.26.4 和 Matplotlib 3.10.6，不需要 GPU 或私有提示。

```bash
shasum -a 256 -c SHA256SUMS
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 tools/test_analysis.py
python3 tools/analyse.py public recomputed
python3 tools/tables.py recomputed
for file in tables/T*.csv; do
  cmp "$file" "recomputed/$(basename "$file")" || exit 1
done
```

分析脚本先检查 public 目录的校验和，核对资格短测、正式生成和独立分项诊断。每题两次运行保持配对，按题重采样 10,000 次，每次在训练三折按总提交数除以总解码秒数重新选择最佳固定深度。首个非空流式包计入端到端时间，纯解码排除该包。区间为逐比较区间，未做多重校正。

每个 kln.jsonl.gz 文件按行存放题目键、内部方法、设备编号、重复编号和轮次列表。轮次依次记录提议数 k、接受草稿数 L、裁剪后的提交数 N、决策次数、额外回读次数、相邻交付间隔与控制器等待时间。两种时间单位均为纳秒。普通解码没有验证轮。完整输出一致性由原主机按原始 ID 核验，公开文件支持按哈希复核。

[论文规则适配](PAPERS.md) · [模型文件指纹](inputs/weights.sha256) · [后端源码指纹](inputs/runtime.sha256) · [P0 数值一致性复验](../../gdn_mtp_p0_20261218_1055/REPORT.md)
