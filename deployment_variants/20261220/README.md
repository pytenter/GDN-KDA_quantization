# Ling 原生 MTP 训练、评测与复算

从仓库根目录执行。已使用 Python 3.12 和 NumPy 1.26.4 验证。命令默认只读，不调用 GPU，不下载权重，也不访问私有语料。

```bash
python3 -B deployment_variants/20261220/verify_release.py
```

脚本检查 P3.3a 的离线追加决策、七方法的共同配对、四种草稿头的质量、首轮 FastMTP 与训练消融。它对照仓库中 P2.7 的原始公开 CSV 字节、起点与 A1 哈希，独立重算按题分层的置信区间、训练排序和速度表。原始候选生成、私有权重映射及回滚在实验机核验，公共脚本只能检查发布的证据。发布文件不含私有题面、输出 token、隐藏层特征、权重或主机身份。

可在临时工作树用下列命令重建派生表。该命令只改写七方法 common.csv、首轮 speed_reps.csv 和 speed_summary.csv，以及消融 native_progress.csv。

```bash
python3 -B deployment_variants/20261220/verify_release.py --write
python3 -B deployment_variants/20261220/verify_release.py
```

[结果索引](../../results/README.md)

## 按实验查找代码

| 实验 | 功能与边界 |
|---|---|
| [四步递归训练](kda_fastmtp_20261220_1633/README.md) | 单层训练、因果采集、与服务对齐、同前缀质量、自然生成和离线分支 |
| [递归训练消融](kda_fastmtp_ablation_20261220_1848/README.md) | 训练网格、三种子、权重映射、逐请求计时、四折选择 |
| [草稿质量](kda_draft_quality_20261220_1429/README.md) | 固定起点、真实候选、封存后评分 |
| [七方法](kda_mtp_baselines_20261220_1117/README.md) | 共享部署和采集代码，历史任务暂停 |
| [P3.3a](../20261219/kda_mtp_p33a_overnight_20261219_2258/README.md) | 第三枚追加的历史实现，已公开的证据限于离线分析 |

## 在授权机器准备副本

从干净检出目录运行下列命令。准备程序只复制清单列出的公开文件，按 [输入清单](public_inputs.json) 恢复各子目录的 fixed 文件并核对摘要。CPU 复算不需要准备副本。

```bash
umask 077
work=$(mktemp -d)
python3 -B deployment_variants/20261220/prepare_inputs.py --out "$work/ling"
```

完整复跑需要私有模型、已审查的本地模型代码、SGLang 0.5.19 部署与原始归档。在该机设置 `P2_TOOLCHAIN_ROOT`（包含 src/sglang-v0.5.19/python）、`KDA_PYTHON`、`P2_TARGET` 和 `P2_DRAFT`。设置 `SOURCE_RUN` 指向已核验的七方法私有部署，保留 private/host.json 和原同级草稿质量归档。训练消融另需 `FZ` 指向首轮私有归档，`SPARE_UUID` 对应已登记的第二张卡，`KDA_DATA_ROOT` 指向私有持久盘。不要把运行输出写入 Git 工作树。

[源码指纹](source_versions.csv) 的 experiment_sha256 对应实验原件，public_sha256 对应发布文件。remote_match 表示已逐字节核对远端原件，local_copy 表示使用本地存档。公开版将主机路径与设备身份改为外部配置，复算脚本可显式指定公开基线。实验期的源文件清单保留原摘要。公开计时表中的设备标识使用别名，引用这些公开文件的校验和按发布字节重新生成。

本次发布在 CPU 上重跑单测和结果复算。GPU 数据来自已完成的实验，未用发布副本重复训练或测速。原始文本、token 序列、隐藏特征、模型权重和运行日志留在私有环境。
