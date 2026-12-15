# Utility-v3 运行代码

[首轮数据与开发报告](../../../results/gdn_mtp_utility_v3/README.md) · [公开复算与环境](../README.md) · [源码清单](sources.json)

[决策](decide3.py)从已观察的提议估计继续判断的价值。正动作锁定最终长度，负动作指定再猜几枚后重新判断。[分派](dispatch3.py)、[CUDA Graph](v3_segments.py)、[在线执行](online3.py)、[筛选与冻结](freeze_control3.py)、[原始收据核查](audit3.py)和[统计](stat3.py)对应不同步骤。

开发筛选使用 [早期执行脚本](screen/online3.py)。后续版本把固定深度的 force 加数字与名为 forced 的对照分开。已中断的早期对照没有进入发布的开发统计。正式核心题采用顶层 online3.py。冻结后每个输入档核心 64 题、扩展 32 题，各三次。此次发布只截取核心题的第一轮完整记录。

## 原归档复跑

按[组装说明](../README.md)准备代码。需要原有 V2 数据归档 old、依赖 previous、模型 models、输入 inputs、input-tokens.json、revisit.json 及 runtime。SPEED-Bench v1.1 使用固定修订 fa4e669bee2a4393c56aa8ed05a7c667897f9590。使用独立目录准备 ops、logs、fit、panel、analysis、checks、results、cache。以下命令基于原始已冻结面板和控制器的副本，在原环境复跑第一张卡的一个独立分片。另一张卡用对应的 g1 和设备 1。

```bash
cd "$RUN3"
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total --format=csv > ops/hardware.csv
TASK=core-r0-g0 bash src/job3.sh 0 ar-core-r0-g0 ar --tuning fit/final-controller.json --repeat 0
TASK=core-r0-g0 bash src/job3.sh 0 online-core-r0-g0 online --tuning fit/final-controller.json --repeat 0
source src/env.sh
"$python" -B src/audit3.py ar-core-r0-g0 core-r0-g0
"$python" -B src/audit3.py online-core-r0-g0 core-r0-g0
```

[全队列](drive3.py)在资格通过后执行开发、核心和扩展面板。只有所有重复完整时才使用 stat3.py 的 core、extend 和 report3.py 的 all 入口。当前截面采用同一个 stat3.py 中的 extract、summary、compare，按题排序后用种子 446 对首轮比较。公开版逐题复核入口是 [verify.py](../verify.py)。
