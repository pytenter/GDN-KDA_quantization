# DraftLatch 轮内预测分析 · 固定预测前五枚连续接受

[中文报告](DAP_FixedTarget5_Results/REPORT.zh.md) · [四张结果表](DAP_FixedTarget5_Results/SUMMARY.md) · [脱敏 ZIP](DAP_FixedTarget5_Results.zip) · [LaTeX 三线表](DAP_FixedTarget5_Results/table_dap_dynamic.tex)

本轮仅做 CPU 离线复算。以 [P1 历史采集](../gdn_tau40_pred_cost_20261225_091236/) 为主，使用 [P0-1 同题记录](../gdn_p01_gpu0_20261225_2247/) 复核。两批共用同一组 32 道已曝光开发题，统计只计一次。考察的事件固定为从第一枚起连续接受至少五枚草稿，排除目标补发。四个观测深度使用完全相同的轮次和标签。

![四个模型与上下文组合的预测表现](DAP_FixedTarget5_Results/figure_dap_dynamic.png)

四组的 AUROC 和 Brier 均随观测增加而改善。22,651 轮中有 7,435 个正例。另在符合原停止策略、可以走到第 4 次决策的 8,172 轮上单独复算。预测指标不能直接换算成解码提速。

## 复核与材料

- [分析代码](DAP_FixedTarget5_Results/analysis.py) 在授权环境从原始收据复算。历史公开分数使用变化的预测位置，只有第 3 次观察与本轮的固定目标相同。
- [脱敏复算脚本](DAP_FixedTarget5_Results/recompute.py) 使用逐题聚合统计，在 CPU 上检查两批结果及 10,000 次按请求分层配对 bootstrap。无需模型或 GPU。
- [运行说明](DAP_FixedTarget5_Results/README.md) · [验证记录](DAP_FixedTarget5_Results/verification.txt) · [区间与逐步变化](DAP_FixedTarget5_Results/bootstrap.csv) · [逐题结果](DAP_FixedTarget5_Results/per_prompt.csv) · [文件校验和](SHA256SUMS)

在本目录下，使用 Python 3.11 和 NumPy 2.3.5 复核。

```bash
shasum -a 256 -c SHA256SUMS
cd DAP_FixedTarget5_Results
python3 -B analysis.py --selftest
python3 -B recompute.py
```
