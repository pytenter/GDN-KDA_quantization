# 2026-12-25 · Qwen3.5 自适应投机解码

## 12 月 26 日 · Qwen3.5-9B 和 4B 正式主实验与动态选深机制

- [双卡正式主实验](../../results/gdn_formal_4090_20261225_135850/) · [八方法主表及 BanditSpec 附表](../../results/gdn_formal_4090_20261225_135850/paper.pdf) · [配对区间与分卡结果](../../results/gdn_formal_4090_20261225_135850/PAIRED.zh.md) · [实验代码](gdn_formal_4090_20261225_135850/)。冻结题单复测 8,064 条，TAU40 相对开发集选定的固定深度，四基准等权解码增益为 **9B +9.326%、4B +8.901%**。
- [单卡 P0-1 机制实验](../../results/gdn_p01_gpu0_20261225_2247/) · [同预算与自然生成结果](../../results/gdn_p01_gpu0_20261225_2247/P01_GPU0_Results/REPORT.md) · [实验代码](gdn_p01_gpu0_20261225_2247/)。独立统计 32 道已曝光开发题。在相同前缀和相同题内草稿预算下，TAU40 相对随机置换每轮平均多交付 **0.883～1.049** 枚 token。

## 12 月 25 日 · Qwen3.5-9B 和 4B 的 SPEED-Bench 独立留出实验

[实验索引](../../results/gdn_speed_tau40_holdout_20261225_121308/) · [中文报告](../../results/gdn_speed_tau40_holdout_20261225_121308/REPORT.zh.md) · [八方法主表](../../results/gdn_speed_tau40_holdout_20261225_121308/SPEED_TAU40_Results/REPORT.md) · [收益与区间](../../results/gdn_speed_tau40_holdout_20261225_121308/SPEED_TAU40_Results/effects.csv) · [代码与复算](gdn_speed_tau40_holdout_20261225_121308/)

高熵 `open_books` 8K、32K 各 32 题，共 1,024 条正式请求。896 条投机输出均与同卡新测 AR 逐 token 一致。TAU40 相对开发集选定固定深度的解码收益依次为 **9B +16.271%、+14.492%** 和 **4B +17.442%、+17.081%**，四个 98.75% 校正区间均高于零。
