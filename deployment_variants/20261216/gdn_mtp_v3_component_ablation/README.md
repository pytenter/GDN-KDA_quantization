# Utility-v3 组件消融代码

[中文报告](../../../results/gdn_mtp_v3_component_ablation_20261216/REPORT.md) · [结果索引](../../../results/gdn_mtp_v3_component_ablation_20261216/README.md) · [协议](PROTOCOL.md) · [完整归档复算说明](REPRODUCE.md)

## 公开数据复核

在仓库根目录执行以下命令。仅需 Python 3.12 标准库和 Bash，无需 GPU、模型或私有归档。

```bash
python3 -B deployment_variants/20261216/gdn_mtp_v3_component_ablation/verify_release.py
```

脚本根据 SHA-256 核对发布文件和实验原始源码，检查九个方案的前缀集合、接受与提交计数，复算 8K、32K 两档吞吐。它还从逐题数据重新聚合 150 个配对比值。四个以 tok/s 为单位的交互项、置信区间和模型拟合需另用完整分析流程复算。

## 完整归档工作流

- 在保有实验原档的独立工作目录中按 [REPRODUCE.md](REPRODUCE.md) 准备环境与输入。公开仓库不含题面、原始生成轨迹、拟合参数、模型权重或独立复算包。仅检出仓库无法从头训练全部预测器。
- `prep.py`、`p0.py` 和 `first.py` 负责归档提取、旧版核对及折外训练。`policy.py`、`matrix.py`、`localcv.py` 和 `transfer.py` 负责策略回放、选择与迁移。
- `statistics_v3.py` 汇总配对统计，`assemble.py`、`figures.py` 和 `report.py` 生成表格、图及报告。`verify.py` 用于完整本地账本，`verify_release.py` 单独用于本次公开版本。
- `export.py`、`panel.py`、`stage.py` 和 `gpu/` 为下一步在线确认做准备。当前独立题单不足，未执行新 GPU 计时。不得把 CPU 动作核对计为在线验证。
