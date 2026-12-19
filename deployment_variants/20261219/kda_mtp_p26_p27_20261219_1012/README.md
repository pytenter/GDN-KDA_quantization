# Ling-3.0-tiny KDA P2.6–P2.7 实验代码

[实验结果](../../../results/kda_mtp_p26_p27_20261219_1012/README.md) · [中文报告](../../../results/kda_mtp_p26_p27_20261219_1012/REPORT.md) · [原环境复跑](REPRODUCE.md) · [相对 P2.1–P2.5 的改动](overlay.patch)

## 从仓库根目录复算

CPU 复算不需要 GPU、模型或题面。已用 Python 3.12.15 和 NumPy 1.26.4 复核。

```bash
python3.12 -m venv .venv-kda-p27
.venv-kda-p27/bin/python -m pip install numpy==1.26.4
PYTHON="$PWD/.venv-kda-p27/bin/python" bash deployment_variants/20261219/kda_mtp_p26_p27_20261219_1012/reproduce.sh
```

[复算入口](reproduce.sh) 校验源码和结果目录的 SHA256SUMS，在新建的临时目录中按 [原始校验清单](archive.sha256) 恢复 110 个文件，再执行原版 [recompute.sh](recompute.sh)。脚本打印临时目录，保留复算结果，仓库内的实测文件保持原样。原包的 README 在仓库里保存为 REPRODUCE.md。该文件中的相对命令适用于恢复后的目录。

检查涵盖 CPU 参考、512 条请求及逐轮记录、资格与微测、重新生成的统计表和报告。跨平台复查时仅允许 T2_paired.csv 的置信区间上下限及 T4_natural.csv 的四元组重复率有不超过 1e-14 的绝对误差。原始收据的哈希必须一致。每条生成文本的核对已在授权服务器完成，公开数据只提供哈希与核对结果。

## 实现入口

- [源码映射与哈希](source_map.json) 以提交 `ead4813f242b34080ccc6c12b7b7e7493914d5c2` 为基准。保留完整 src 目录，复算无需另行应用补丁。
- [草稿 MLA 内核](src/draft_mla.py)、[路由](src/extend_route.py)、[微测](src/micro.py) 和 [分片选择](src/select_route.py) 只对提交后的草稿延伸引入分组 Split-KV。
- [推理入口](src/runner.py)、[单卡启动](src/single.sh)、[可恢复队列](src/supervise.py) 及 [回放](src/branches.py) 依赖既有私有 GPU 环境，详见 [复跑条件](REPRODUCE.md)。
- [自然生成统计](src/online_stats.py)、[回放统计](src/fork_stats.py)、[独立核验](src/verify.py) 和 [报告生成](src/make_report.py) 可以在 CPU 上运行。
