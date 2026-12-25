# TAU 阈值敏感性结果

先看 tables/REPORT.md。保留同目录的两张 SVG。只含已曝光题号、分卡索引、计数、时钟和结果摘要，无原始输入输出、设备标识、权重或绝对路径。估计单位为题，MT 双轮绑定，分层配对重采样 50,000 次。逐项区间用于探索。

在本目录执行以下命令，可复算五份统计表。需要 Python 3.10+、NumPy 和 GNU coreutils。

```bash
sha256sum --quiet -c CHECKSUMS.sha256
python3 -B recompute.py
```

anchor_check.csv 记录历史一致性核查，逐 token 一致性及私有收据审计在原服务器完成。公开数据只支持计时统计复算。请使用 recompute.py，score.py 的命令行入口面向原私有运行目录。
