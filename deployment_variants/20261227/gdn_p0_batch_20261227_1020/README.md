# 四卡 P0 实验与复算

[实测结果与未完成范围](../../../results/gdn_p0_batch_20261227_1020/) · [汇总表](../../../results/gdn_p0_batch_20261227_1020/TABLES.md)

在仓库根目录使用 CPython 3.11、NumPy 2.3.5，保留 Python 断言。公开复算不使用 GPU，不读取原始文本，也不会恢复训练或生成任务。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B deployment_variants/20261227/gdn_p0_batch_20261227_1020/verify_release.py
```

- 核对两端源码、服务器归档和本次发布的 SHA-256。运行上海 P0-A/B 的原始公开复算程序，重建 9B 固定深度和 4B 最终归档中的统计、区间和论文表。另用 [verify_counts.py](verify_counts.py) 独立检查请求、批次、同卡 AR 摘要、深度和吞吐。
- [recompute_dev.py](recompute_dev.py) 按 9B 题序、分卡、每组 104 题与协议校验已配齐的开发组合。缺测状态单列。该脚本不选定 k。[export_paired_dev.py](export_paired_dev.py) 是私有运行区的只读导出入口，要求从原运行目录调用并指定新的空目录，公开复算不依赖私有导出。
- [analyze_mechanism.py](analyze_mechanism.py) 从 4B 匿名批次复算混合宽度、填充量与交付量。 [tables.py](tables.py) 从各组统计生成汇总，包含已发布的本地 P0-C。核验程序将临时生成的三份结果与发布文件逐字节比对。

## 运行版本

[上海单请求变更](ab/) 与 [P0-C 的公共代码](../../20261226/gdn_p0c_hibana_20261226_1132/code/) 共用原始脚本，仅替换 audit.py 和 overlay.py。原始清单中的两份交付说明不属于可执行代码，未再分发。上海全组统一使用 1,024 的预填充分块，原始显存限制与修订说明见 [reason.md](ab/reason.md)。

[多请求代码](src/) 对应上海版本。本地对应版本仅用 [logic_d_local.py](adapt/logic_d_local.py) 替换 src/logic_d.py，分别核对两份 sha256 清单。两份 graph.diff 记录对自适应 CUDA Graph 元数据的修订。新版本保留协议兼容且已封存的非自适应批次，每批的 protocol_id 随数据保留。上海的 [restore_capacity.py](adapt/restore_capacity.py) 仅用于核查特定的两条推理前 KV 池不足记录，保留原始失败，不改写生成结果。

完整 GPU 复现需已授权的私有 SGLang 部署、原始题单、模型、预测参数、设备锁与缓存。公开目录不含这些资产。不要在公开副本中直接调用私有队列或恢复脚本。
