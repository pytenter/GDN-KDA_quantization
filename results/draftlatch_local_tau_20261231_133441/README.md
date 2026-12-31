# DraftLatch · 双 RTX 4090 的 τ 扫描

[完整中文报告](REPORT.zh.md) · [实验源码](../../deployment_variants/20261231/draftlatch_local_tau_20261231_133441/) · [下载脱敏结果包](DraftLatch_LocalTau_Fast_Results.zip) · [复算记录](RECOMPUTE.txt) · [ZIP 校验值](DraftLatch_LocalTau_Fast_Results.zip.sha256)

**复测点估计最高的是 0.47，建议保留默认值 0.40。** 两模型综合解码收益为 +0.310%，95% 配对区间跨零。两卡方向相反，原 56 题与新增 56 题也反向。排名来自开发集，多进程负载影响了部分 4B 计时。本次结果与 [DL20556 主实验](../draftlatch_single104_20261229_2330/) 分开保存。

| τ | 初筛综合 | 复测综合解码 [95%] | 9B 解码 | 4B 解码 | 复测端到端 |
|---|---:|---:|---:|---:|---:|
| 0.47 | +0.490% | +0.310% [−1.520%, +2.270%] | +0.494% | +0.126% | +0.387% |
| 0.40 | 参照 | 参照 | 参照 | 参照 | 参照 |
| 0.37 | +0.545% | −0.559% [−2.059%, +0.982%] | −0.104% | −1.012% | −0.668% |
| 0.60 | +0.680% | −0.951% [−2.558%, +0.838%] | −0.969% | −0.933% | −0.713% |

## 数据与复核

- [初筛 25 档](tables/screen_ranking.csv) 和 [复测四档](tables/retest_ranking.csv) 分别排名。每模型初筛 56 题，复测 112 题，MT 双轮按对话配对。程序锁定 0.60、0.37、0.47，与 0.40 同组复测。见 [原题与新增题](tables/passes.csv)。
- [匿名明细](anonymous.csv) 含 3,712 条初筛和 1,024 条复测，每卡 2,368 条。另有 448 条资格检查。4,480 条投机输出与同批 A1 对齐，790,309 个交付轮，768 组重复轨迹无变化，见 [审计摘要](audit.json)。
- [逐项区间](split_points.csv) · [分卡、删基准与同时区间](sensitivity.csv) · [执行开销](mechanism.csv) · [共卡标记](overlap.csv) · [逐档负载](load_by_threshold.csv) · [同卡配对秒数](retest_card_contrasts.csv)。未删慢样本。报告保留等待超时、MT 长度校验修复和 9B 显存不足后恢复的经过。
- [结果原始清单](SHA256SUMS) 对应压缩包内容。下载后可在解压目录运行 `python3 -B recompute_public.py`。从仓库根目录运行 [verify_release.py](../../deployment_variants/20261231/draftlatch_local_tau_20261231_133441/verify_release.py) 可进一步核验 ZIP 与展开文件一致、原始运行脚本摘要及公开统计。
