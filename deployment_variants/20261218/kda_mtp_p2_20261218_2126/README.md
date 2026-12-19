# Ling-3.0-tiny KDA 原生 MTP 实验代码 · P2.1–P2.5

[结果索引](../../../results/kda_mtp_p2_20261218_2126/README.md) · [中文结论](../../../results/kda_mtp_p2_20261218_2126/SUMMARY.md) · [原环境复跑](REPRODUCE.md) · [运行与发布文件哈希](source_map.json)

## 仅用公开数据复算

从仓库根目录执行，使用 Python 3.12。实测环境为 NumPy 1.26.4 和 Matplotlib 3.10.6。复算无需 GPU、权重或原始题面。

```bash
python3.12 -m venv .venv-kda-p2
.venv-kda-p2/bin/python -m pip install numpy==1.26.4 matplotlib==3.10.6
PYTHON="$PWD/.venv-kda-p2/bin/python" bash deployment_variants/20261218/kda_mtp_p2_20261218_2126/reproduce.sh
```

脚本先校验两个目录的 SHA256SUMS、题单和队列哈希，再在全新临时目录检查 CPU 参考实现、重算 T2–T6 和五张图，用独立二分法核对全部严格配对动作与留出时钟。T1、T7 来自现场记录。脚本会打印复算目录。跨平台比较使用数值容差，接近零的查表训练误差不比较最大误差的下标。

## 代码入口

| 范围 | 文件 |
|---|---|
| 冻结清单、输入与资格 | [prepare.py](src/prepare.py) · [inputs.py](src/inputs.py) · [cpu.py](src/cpu.py) · [queuecheck.py](src/queuecheck.py) |
| 模型和变宽验证 | [runner.py](src/runner.py) · [worker.py](src/worker.py) · [numeric.py](src/numeric.py) · [numeric_mla.py](src/numeric_mla.py) · [grouped.py](src/grouped.py) |
| 同前缀回放和诊断 | [snapshot.py](src/snapshot.py) · [branches.py](src/branches.py) · [layers.py](src/layers.py) · [evidence.py](src/evidence.py) |
| 单卡离线队列 | [single.sh](src/single.sh) · [offline.sh](src/offline.sh) · [supervise.py](src/supervise.py) · [monitor.py](src/monitor.py) |
| 统计与验证 | [online_stats.py](src/online_stats.py) · [cost.py](src/cost.py) · [oracle.py](src/oracle.py) · [fork_stats.py](src/fork_stats.py) · [verify_panel.py](src/verify_panel.py) |

## 私有环境复跑条件

原实验使用 SGLang 0.5.19，单张普通 RTX 4090，Ling-3.0-tiny BF16 权重和 KV、FP32 KDA、32 槽 ReplaySSM。草稿来自 Ling-3.0-tiny-base 第 24 层。公开代码是实验增量。原始题面、授权权重、SGLang 环境和现场私有收据需另行提供。

将 src 放入私有运行目录，另复制同一份代码到 export_src 供离线归档使用。不要在本仓库的结果目录直接启动 GPU 任务。在实际环境设置 P2_HOST、P2_GPU_UUID、P2_TOOLCHAIN_ROOT（含 toolchains、.conda、src）、P2_TARGET、P2_DRAFT 和 P2_REF_TOKENIZER。模型和 tokenizer 路径均须为绝对路径。启动器保留主机、显卡、空闲容量、权重和单实例锁检查。

source_map.json 分列原源文件、现场部署、脱敏模板及本次发布的 SHA256。部署模板参数化了主机、显卡和路径。verify_panel.py 的报告尾部指向本仓库复算脚本。snapshot.py 仅去掉了文件末尾多余的空行。原服务器部署目录中的 online_stats.py 与最终归档分析版本相差一个 k 列，发布采用生成正式结果的归档分析版本。私有导出程序处理原始数据，导出目录须经脱敏再分享。
