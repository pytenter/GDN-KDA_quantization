# 服务器上的调度版本

## 2027 年 1 月 1 日 · DraftLatch Table 2 组件消融

[结果与复核包](../results/draftlatch_table2_4090_20270101_171938/) · [中文报告](../results/draftlatch_table2_4090_20270101_171938/review/REPORT.zh.md) · [Table 2 PDF](../results/draftlatch_table2_4090_20270101_171938/review/Table2.pdf) · [实验代码与复算](../deployment_variants/20270101/draftlatch_table2_4090_20270101_171938/)

五任务等权解码吞吐相对 Static-5 提升 **9B 14.017%、4B 15.544%**，相对 Stepwise 提升 **0.454%、2.068%**。普通 RTX 4090 新测 1,536 条，另复用 2,048 条历史计时，仅合并相对变化。


[2027-01-01 DraftLatch 八方法吞吐对比与 CPU 复算](20270101/draftlatch_dl8_4090_20270101_095500/) · [实验结果](../results/draftlatch_dl8_4090_20270101_095500/)

[2027-01-01 DraftLatch 对 SVIP 的三任务测速与 CPU 复核](20270101/draftlatch_bench4090_20270101_013045/) · [实验结果](../results/draftlatch_bench4090_20270101_013045/)

[2026-12-23 Qwen3.5-4B 全深度复核与 SpecDec++ 适配](20261223/gdn_4b_512_20261223_1354/) · [实验结果](../results/gdn_4b_512_20261223_1354/)

[2026-12-16 Utility-v3 三轮最终版的运行与复算](20261216/gdn_mtp_utility_v3/final/README.md) · [统计脚本](20261216/gdn_mtp_utility_v3/final/recompute.py) · [最终结果](../results/gdn_mtp_utility_v3/final_20261216/README.md)

[2026-12-16 Utility-v3 阶段分析与复算](20261216/gdn_mtp_utility_v3/recompute.py) · [数据及运行说明](../results/gdn_mtp_utility_v3/progress_20261216/README.md)

[2026-12-15 Utility-v3 与 Utility-v4 的部署、运行和复算](20261215/README.md)

[2026-12-12 至 13 日的长解码、MTP 和判题代码](../results/release-20261213.md) · [环境变量和依赖](20261213/README.md)

主目录收录开发工作区的代码。这里的每份补丁都从同一发布底本与服务器实存脚本生成。文件名中的双连字符对应目录分隔符。可以在单独的副本上逐个应用，例如从根目录执行：

```bash
git apply --check deployment_variants/rental/fleet_swap_20261202--run_slot.py.patch
git apply deployment_variants/rental/fleet_swap_20261202--run_slot.py.patch
```

| 目录 | 对应代码 |
|---|---|
| `ling/` | Ling 上的槽位执行、KDA worker、状态汇总，以及 KDA 首批结果回收器 |
| `rental/` | 租用节点的槽位执行、状态汇总和任务交接脚本 |

Ling 上的 `run/kda_rental_20261201/results_graph.py` 对应主目录的 `kda_rental/results.py`。同一部署目录的 `results.py` 由 Ling 版补丁重建。`kda_rental/` 和 `kda_cuda_graph/` 在服务器控制目录分别部署到 `run/kda_rental_20261201/` 和它的 `kda_cuda_graph/` 子目录。辅助节点的部署代码在 `fleet_swap_20261202/host55*.py`。

GDN 的图模式完整入口保存在 `gdn_cuda_graph/gdn_sglang_graph.py`，也可以从 eager 入口和 `entry.patch` 生成。性能 A/B 的四份候选源码由 `python decode_ab/build.py /tmp/gdn-kda-candidates` 在指定目录生成。已发布的每份补丁都以其对应底本为准。

[2026-12-07 PRO 6000 与长序列源码](20261207/README.md) · [2026-12-08 表一冻结及迁移评测](20261208/README.md)

[2026-12-11 GDN FP32 ReplaySSM 实现与复现](20261211/gdn_replay_motivation/README.md)
