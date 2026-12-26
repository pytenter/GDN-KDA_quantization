# Qwen3.5 双卡正式主实验与 BanditSpec 对照

[完整中文报告](GDN_Formal_4090_Results/REPORT.md) · [配对区间与分卡结果](PAIRED.zh.md) · [论文表格 PDF](paper.pdf) · [部署及复核代码](../../deployment_variants/20261225/gdn_formal_4090_20261225_135850/)

两张普通 RTX 4090 各自 TP1、batch 1。每卡 4,032 条，共 8,064 条新计时，八方法主表 7,168 条，补充组 BanditSpec-4 另有 896 条。服务端核验 7,168 条投机输出全部与同卡本轮 896 条 AR 参考逐 token 一致。每模型每法 448 条。两阶段约用时 7 小时 19 分钟，另做归档复核。

| 模型 | TAU40 解码相对 AR | 相对 Best Fixed 的解码收益和 95% 区间 | 相对 Best Fixed 的端到端收益 | 相对 SVIP 的解码收益 |
|---|---:|---:|---:|---:|
| 9B | 2.612× | +9.326% [+8.571%, +10.034%] | +7.596% | +4.629% |
| 4B | 2.597× | +8.901% [+8.422%, +9.372%] | +7.309% | +7.550% |

冻结题单复测。MT-Bench 64 场双轮对话的第二轮共用本轮 AR 历史。GSM8K、HumanEval 各 128 题。三个短任务最多 1,024 枚。SPEED-Bench 高熵 open_books 8K、32K 各 32 题，最多 4,096 枚。使用开发集选定的固定深度。四基准等权，SPEED 各档权重 1/8。两卡先各自计算吞吐比，再取几何平均。每题每方法只计一次，区间反映题间抽样的不确定性。按题分层配对重采样 50,000 次，10 个分任务对 Fixed 解码主比较另给 99.5% 同时校正区间。

## 材料与复算

- [逐请求](GDN_Formal_4090_Results/requests.csv) · [任务队列](GDN_Formal_4090_Results/jobs.csv) · [吞吐](GDN_Formal_4090_Results/rates.csv) · [收益及区间](GDN_Formal_4090_Results/comparisons.csv) · [两卡方向](paired_by_card.csv) · [深度分布](GDN_Formal_4090_Results/depth.csv)
- [主表 PDF](TAU40_Main_Eight.pdf) · [主表 LaTeX](GDN_Formal_4090_Results/TAU40_Main_Eight.tex) · [补充表 PDF](TAU40_Bandit_Fairness.pdf) · [补充表 LaTeX](GDN_Formal_4090_Results/TAU40_Bandit_Fairness.tex)

在本页所在目录执行，需 Python 3.10+ 和 NumPy。macOS 可用 `shasum -a 256 -c` 代替 `sha256sum -c`。

```bash
set -eu
sha256sum -c CHECKSUMS.sha256
cd GDN_Formal_4090_Results
sha256sum -c CHECKSUMS.sha256
python3 -B recompute.py
```

原始脱敏包 `GDN_Formal_4090_Results.zip` 的 SHA-256 为 `150645f208b94b981573ffd7301e3ced02551808c9cdb6ca28e54cdfb2585c29`。仓库按原包目录展开，保留包内校验清单。PDF 和分卡补充复核置于包外。公开记录可核对请求、时间、逐轮动作和表格，逐 token 比对依赖授权机私有输出。
