# Utility-v3 多轨迹实验代码

[本轮结果](../../../results/gdn_mtp_v3_multiref_20261216_2140/README.md) · [中文报告](../../../results/gdn_mtp_v3_multiref_20261216_2140/REPORT.md) · [冻结协议](PROTOCOL.md) · [原始归档复算说明](REPRODUCE.md)

本目录对应 2026 年 12 月 16 日启动、17 日完成的 Qwen3.5-9B 原生 MTP 工程试点。基于 661aa79a7c4fa2cb0111a2b64b2b7d6b6106e00a 的工作树包含当时尚未提交的部署代码。实际使用的版本以实验收据中的文件哈希为准。

## 在干净的仓库检查结果

在仓库根目录用 Python 3.11 或更新版本执行。第一条只用标准库，不下载数据，不生成推理请求。第二条为可选的内存测试，环境需要 NumPy。

```bash
D=deployment_variants/20261216/gdn_mtp_v3_multiref_20261216_2140
python3 -B "$D/verify_public.py"
python3 -B "$D/selftest.py"
```

[公开复算](verify_public.py) 校验两个目录的 SHA-256、任务计数、输入输出摘要、同卡与换卡配对、自然解码总吞吐、共同位置加权吞吐、控制器与轨迹分解、相同草稿预算分配和 GPQA 汇总。自动读取 CSV 和 gzip 文件。复算读取已抽取的正确性标签。重判原文、核验逐 token 输出和重新执行 GPU 路径需要原始归档。

## 实际执行路径

| 用途 | 代码 |
|---|---|
| 冻结题目、来源与动作 | [panel.py](panel.py)、[config.py](config.py)、[p0.py](p0.py) |
| 双卡调度和单卡启动 | [driver.py](driver.py)、[q.sh](q.sh)、[run.sh](run.sh) |
| 原生 NEXTN、图与状态 | [online3.py](src/online3.py)、[v3_segments.py](src/v3_segments.py)、[paired_deep.py](src/paired_deep.py)、[attention.py](src/attention.py)、[draft_grouped.py](src/draft_grouped.py) |
| 控制器、成本和决策检查 | [dispatch3.py](src/dispatch3.py)、[live.py](src/live.py)、[predict3.py](src/predict3.py)、[reference.py](src/reference.py)、[parity.py](src/parity.py) |
| 同前缀分支与分配 | [fork_live.py](src/fork_live.py)、[panel_stats.py](panel_stats.py)、[allocation.py](allocation.py) |
| 私有收据复算、统计与报告 | [verify_ledger.py](verify_ledger.py)、[recheck.py](recheck.py)、[common.py](common.py)、[other.py](other.py)、[finish.py](finish.py)、[report.py](report.py) |

[版本对照](source_map.json) 记录了原始哈希。src 目录为本轮在线入口、分支与校验使用的部署源码和本地导入依赖。完整冻结目录还包含与本轮无关的历史程序，保留其摘要。上层 fork_live.py 是 build.py 使用的覆盖文件，和 src 内的实跑版本逐字节相同。build.py 和 make_fork.py 供有上一轮私有源码的人追溯构建过程。校验器使用已处理重复资格题的第二版。

## 完整复现的前置条件

- 使用授权的 Qwen3.5-9B 权重和相同 tokenizer、已验证的 SGLang 运行树、上一轮的训练档案与控制器、私有题单和原生收据。运行设备为两张 RTX 4090，每张独立 TP1，batch 1。引擎为 SGLang 0.5.19、PyTorch 2.9.1+cu128、Triton 3.5.1。模型修订、运行参数、各任务分片见 [run_manifest.json](../../../results/gdn_mtp_v3_multiref_20261216_2140/run_manifest.json)。
- 原始冻结校验使用未改动的私有运行包。使用公开代码另建部署时，用 GDN_DEPLOY_ROOT 指定含 ops、models、预热清单和 src/env_gpu.sh 的基础目录，参见 [环境模板](../../20261215/gdn_mtp_utility_v3/env_gpu.sh)。保留原有哈希，另生成新部署的版本清单。不要对原测量目录直接执行生成脚本。
- 发布时将启动根目录和历史独立检查脚本的设备 ID 改为环境变量，去掉 finish.py 的私有 ZIP 自动打包，并清理旧版 control_cuda.py 的一处行末空格。GPQA 评分脚本与仓库相同。原 protocol.py 与公开文件仅在 target_path 的模型位置配置处有差异，原评分哈希见 [scorer.json](../../../results/gdn_mtp_v3_multiref_20261216_2140/scorer.json)。公开运行参数省略服务地址、端口和私有文件位置。
- 独立确认尚未启动。不要在本轮的分析中混入剩余留出题。
