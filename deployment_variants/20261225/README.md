# 2026-12-25 · Qwen3.5 自适应投机解码

## 12 月 25 日 · Qwen3.5-9B 和 4B 的 SPEED-Bench 独立留出实验

[实验索引](../../results/gdn_speed_tau40_holdout_20261225_121308/) · [中文报告](../../results/gdn_speed_tau40_holdout_20261225_121308/REPORT.zh.md) · [八方法主表](../../results/gdn_speed_tau40_holdout_20261225_121308/SPEED_TAU40_Results/REPORT.md) · [收益与区间](../../results/gdn_speed_tau40_holdout_20261225_121308/SPEED_TAU40_Results/effects.csv) · [代码与复算](gdn_speed_tau40_holdout_20261225_121308/)

高熵 `open_books` 8K、32K 各 32 题，共 1,024 条正式请求。896 条投机输出均与同卡新测 AR 逐 token 一致。TAU40 相对开发集选定固定深度的解码收益依次为 **9B +16.271%、+14.492%** 和 **4B +17.442%、+17.081%**，四个 98.75% 校正区间均高于零。
