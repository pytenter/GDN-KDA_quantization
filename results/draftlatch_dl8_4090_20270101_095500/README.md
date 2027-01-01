# DraftLatch 八方法吞吐对比 · Qwen3.5-9B 和 4B

[中文报告](REPORT.zh.md) · [八方法解码与端到端 CSV](八方法吞吐对照.csv) · [逐请求数据](release/share/timings.csv) · [结果 ZIP](DL8_4090_Results.zip) · [运行代码与复算](../../deployment_variants/20270101/draftlatch_dl8_4090_20270101_095500/)

## 留题结果

以两任务等权几何平均计算，DraftLatch 相对开发集选定的 Best Fixed，9B 快 **1.333%**，4B 快 **1.115%**。相对 SVIP，9B 快 **4.081%**，4B 快 **5.796%**。

分任务方向不同。相对 Best Fixed，RoleBench 的 9B 和 4B 分别慢 0.595% 和 1.166%，Arena-Hard v2.0 Creative Writing 分别快 3.298% 和 3.448%。四个比较的 Bonferroni 校正区间均未跨零。[收益及区间](release/share/effects.csv) 和 [RoleBench 合簇复核](release/share/rb_cluster.csv) 保留了负结果。

下表为纯解码吞吐，单位 tok/s。RB 表示 RoleBench，AH 表示 Arena-Hard v2.0 Creative Writing，GM 为两项吞吐的等权几何平均。

| 方法 | 9B RB | 9B AH | 9B GM | 4B RB | 4B AH | 4B GM |
|---|---:|---:|---:|---:|---:|---:|
| Aligned AR | 53.007 | 52.957 | 52.982 | 93.468 | 93.234 | 93.351 |
| Best Fixed | 84.293 | 87.692 | 85.976 | 143.750 | 151.105 | 147.381 |
| Draft & Verify | 79.886 | 86.493 | 83.124 | 131.356 | 144.583 | 137.811 |
| SpecDec++ | 77.595 | 79.286 | 78.436 | 110.796 | 123.947 | 117.187 |
| SVIP | 80.079 | 87.497 | 83.705 | 133.257 | 148.896 | 140.860 |
| OWO | 80.326 | 85.180 | 82.718 | 134.830 | 145.945 | 140.277 |
| BanditSpec-15 | 72.239 | 79.858 | 75.953 | 122.865 | 137.400 | 129.929 |
| DraftLatch | 83.791 | 90.584 | 87.121 | 142.073 | 156.315 | 149.024 |

## 实验范围

普通 RTX 4090 双卡分工，GPU 0 运行 9B，GPU 1 运行 4B。单卡 TP1、batch 1，贪心解码，最长 1,024 枚，自然停止。DraftLatch 使用 single104、τ=0.40、最大深度 15。每个模型每项任务用 40 道开发题扫描 k=1 至 15，四组均选定 k=2。随后在各自另外 80 道题上同卡重新测量八个方法。[开发集曲线](release/share/dev_grid.csv) 和 [留题吞吐](release/share/rates.csv) 分开保存。

本轮是查看过三任务实验结果后选择的补充测试。区间反映固定所选 k 后的题目抽样不确定性。所有速度来自本轮，未并入上一轮三任务计时或 RTX 4090 D 主表。

## 复核材料

全程用时 6 小时 37 分 21 秒。资格检查 176 条另计，开发与留题各 2,560 条正式计时。原始回执审计记录 480 条 AR 和 4,640 条与相应 AR 一致的投机输出。公开版可从脱敏计时独立复算。

- [审计摘要](audit.json) · [计时协议](release/share/protocol.json) · [遥测摘要](release/share/telemetry.json) · [方法顺序](release/share/ordering.csv)
- [包内报告](release/share/REPORT.zh.md) · [原始 ZIP 校验值](DL8_4090_Results.zip.sha256) · [归档清单](SHA256SUMS) · [复算输出](RECOMPUTE.txt)

在仓库根目录运行

```bash
python3 -B deployment_variants/20270101/draftlatch_dl8_4090_20270101_095500/verify_release.py
```
