# Utility-v4 历史反馈使用与验证

[正式结果](../../../results/gdn_mtp_target_feedback_v4/README.md) · [公共环境和复算](../README.md) · [源码清单](sources.json)

[采集](revised_collect.py)、[同前缀分支](revised_fork.py)、[历史特征](historyR.py)、[训练及成本](trainS.py)、[部署](runtimeS.py)、[在线引擎](onlineS.py)、[冻结](freezeS.py)、[队列](queueS.py)、[验收](auditS.py)及[配对统计](onlineStatsS.py)是主要入口。原始采集及辅助诊断与最终运行分开。验证阶段只读取已提交路径提供的反馈。正式控制器选定 compactD 后以同一特征族拟合加权对照。

## 使用原归档

按[组装说明](../README.md)建立新的源码树。RUN4 指向修正决策价格后的独立副本，需有原始模型、SGLang 覆盖、输入、panel2、v3、ops、logs、checks、fit、analysis、results 及报告目录。原始分析需保留上一级历史成本和 pilot1、pilot2、baseR、fastprice 的归档。重新拟合时用 linkS.py focus、trainS.py selection、evalS.py selection 和 bundleS.py selection devS。开发收据完整后由 freezeS.py 生成正式控制器与任务单。旧决策价格只用于 costCheckS.py 的敏感性分析。

以下命令展示原控制器与题单就绪后的独立分片，使用空结果目录。每轮在两卡上各跑普通和投机分片，序号 0、1、2 逐次换卡，组内顺序见 queueS.py。

```bash
cd "$RUN4"
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total --format=csv > ops/hardware.csv
RUNNER=onlineS TASK=test-r0-g0 PANEL_TASKS=fit/test-jobs.json bash src/job4.sh 0 ar-test-r0-g0 ar --tuning fit/finalS.json --repeat 0
RUNNER=onlineS TASK=test-r0-g0 PANEL_TASKS=fit/test-jobs.json bash src/job4.sh 0 new-test-r0-g0 online --tuning fit/finalS.json --repeat 0
```

在包含完整原始记录、退出状态和 verified.json 的分析副本中复算。不要在仍在写入的目录运行。以下脚本处理私有归档，公开数据只需 [verify.py](../verify.py)。

```bash
source src/env.sh
export CUDA_VISIBLE_DEVICES=''
"$python" -B src/onlineStatsS.py dev
"$python" -B src/onlineStatsS.py test
"$python" -B src/subsetsS.py
"$python" -B src/reportS.py
"$python" -B src/evidenceS.py dev test
"$python" -B src/verifyLocalS.py dev test
```
