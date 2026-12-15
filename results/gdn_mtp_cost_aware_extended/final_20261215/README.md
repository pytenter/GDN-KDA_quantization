# Qwen3.5-9B 自适应 MTP 双卡实测 · 2026-12-15

**把 Utility-v2 的草稿上限从 7 提到 15，8K 的解码吞吐提高 1.899%，32K 提高 0.297%。两组按题重采样的 95% 区间都包含零。** 在这批新提示上，还没有证据表明提高上限能稳定加速。

[全部方法的中文表](methods.csv) · [完整实验报告](REPORT.md) · [运行代码与命令](../../../deployment_variants/20261213/gdn_mtp_cost_aware_extended/dual/README.md) · [配置和分卡清单](manifest.json) · [文件校验](SHA256SUMS)

## 在线自由生成

每个长度 64 个独立提示，每个提示重复三轮。同题、同轮、同卡配对。吞吐为首个非空流式包之后的提交 token 总量除以对应解码总秒数。95% 区间按提示整体重采样 10,000 次。下表单位为 tok/s，胜出次数逐题逐轮对比。

| 输入 | 上限 7 | 上限 15 | 吞吐变化 | 变化的 95% 区间 | 15 更快 | 输出哈希相同 |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 131.672 | 134.172 | +1.899% | −8.702% 至 +13.961% | 81/192 | 3/192 |
| 32K | 124.714 | 125.084 | +0.297% | −7.045% 至 +8.498% | 71/192 | 0/192 |

8K 每轮多提交 11.99%，每轮耗时增加 9.90%。32K 每轮多提交 5.20%，耗时增加 4.89%。提交增量大部分被新增耗时抵消。8K 的三次相同输出来自同一道题。两档自由生成路径、控制器和 ReplaySSM 槽数存在差异，不能把总吞吐差异全部归因于深度。按各组总量计算时，8K 最高点为上限 15 的 dloop-full（142.367），32K 为上限 15 的 svip-opt（126.339）。各方法的实现和适用范围见完整报告。

- [跨上限逐题统计](online/horizon.csv)与[上限变化拆解](depth-paired.csv)给出全样本及可比较的同输出数据。utility 是在新数据划分上重新拟合的 V1 对照。旧 V1 使用不同题集。
- [Kmax 7 汇总](online/k7/new-summary.csv)、[逐请求](online/k7/new-requests.csv)、[配对统计](online/k7/new-statistics.csv)、[配对明细](online/k7/new-pairs.csv.gz)、[开发集选型](fit/k7/selection.json)
- [Kmax 15 汇总](online/k15/new-summary.csv)、[逐请求](online/k15/new-requests.csv)、[配对统计](online/k15/new-statistics.csv)、[配对明细](online/k15/new-pairs.csv.gz)、[开发集选型](fit/k15/selection.json)
- [旧 V1 全量汇总](prior/table1-summary.csv)和[逐请求](prior/table1-requests.csv)共 5,376 条，包含[12 月 14 日快照](../README.md)的 4,544 条，新增 832 条。两批记录按原始收据哈希核对，不能将旧快照另加一次。

## 为什么离线结果更高

[同前缀事后最优对照](oracle.csv)只用 32 槽扫描中严格一致的前缀，每个深度实测三次。给定每个前缀下各档实际提交量和耗时，在总提交量除以总耗时的目标下选深度。最低深度固定为 3 时，8K 的上限从 147.965 增至 166.091，32K 从 144.362 增至 163.486。只有约 22.94% 和 27.62% 的前缀在更高上限下选择了超过 7 的深度。在线控制器要提前判断该在哪些轮次继续，并支付观察和决策成本。这两项实验使用不同提示与计时边界，不能相减估算控制器损失。

[扫描数据](../analysis/) · [交叉回放](../cross-analysis/) · [预测器开销](fit/) · [观察成本敏感性](sensitivity/) · [十张图和绘图数据](figures/)

## 覆盖与口径

两张普通 RTX 4090 独立执行 TP1、batch 1。Qwen3.5-9B 使用 BF16 权重和 KV、FP32 ReplaySSM、完整历史和原生 MTP，目标验证与草稿延伸均用 32 路分组 Split-KV。SPEED-Bench v1.1 的 [128 个冻结输入](../planned/held-out-inputs.csv)关闭思考，贪心生成，遇 EOS 停止，上限 4,096。上限 7 使用 16 槽，上限 15 使用 32 槽。

| 覆盖项 | 请求数 |
|---|---:|
| 上限 7，含普通解码 | 4,608 |
| 上限 15，含普通解码 | 5,184 |
| 两表共用的普通解码 | 384 |
| 去重后正式请求 | 9,408 |
| 其中投机解码 | 9,024 |

[分卡统计](online/device-summary.csv)中 GPU 0 完成 4,312 条，GPU 1 完成 5,096 条。[63 条资格核对](qualification-comparison.json)、预热和诊断均单列。首轮汇总误把两档合计的 384 对当成每档要求，已[修正检查](../../../deployment_variants/20261213/gdn_mtp_cost_aware_extended/dual/group-check.patch)并从原始记录重新核验，每档 192 对。[双卡核验结果](online/dual-verified.json)记录原运行清单哈希。公开版删除设备标识、私有路径和原文，文件哈希以本目录 SHA256SUMS 为准。逐条记录的 receipt_sha256 指向原始私有收据。

## 复算

从仓库根目录执行，无需模型或 GPU。第一条核对逐请求吞吐、两档共用记录、卡内配对和原快照。第二条从已发布的深度扫描逐次计时重算离线上限。第三条核对上一次发布的扫描与交叉回放。

~~~bash
R=results/gdn_mtp_cost_aware_extended
python3 -B "$R/final_20261215/verify.py"
python3 -B "$R/final_20261215/oracle.py"
python3 -B "$R/verify.py"
~~~
