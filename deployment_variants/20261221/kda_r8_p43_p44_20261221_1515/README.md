# Ling R8 · P4.3 与 P4.4

本次运行标识为 `kda_r8_p43_p44_20261221_1515`。部署基线为 `2d93ad1777171c096708d163b5c2e879b6f148f0`。仅用该版本已曝光的 32 道题和 128 道外部训练题。使用原 P4.2 的输入清单、历史回归和同一 R8 导出。本次只发布代码。每卡计划完成 32 题 × 9 组 × 3 遍，共 864 个自然请求。最终统计应以两卡完成后的独立核验为准。

## 方法和核验范围

| 组别 | 选择方式 |
|---|---|
| Native3、Segmented3 | 原生固定 3 枚和分段固定 3 枚，用于测量分段开销 |
| C3、Q23 | P4.2 的 C3 与读取前两枚后一次决定 2 或 3 枚的对照 |
| A | 只观察第一枚，立即锁定最终草稿深度 |
| B、C | 允许继续观察，分别每次增加 1 枚或 2 枚 |
| D、D0 | 动态选 1 或 2 枚的观察间隔。D0 在反向拟合时把额外判断费用设为零，执行时仍付出真实开销 |

A、B、C、D、D0 的可选最终深度为已观察位置到 15 枚。每次实际判断只读回一个动作。自然生成使用两张独立 RTX 4090，单卡 TP1，batch 1。FP32 KDA、32 槽 ReplaySSM、BF16 完整 KV、16 路 Split-KV 和 R8 草稿头保持一致。首包后的吞吐取总交付 token 除以总解码秒数。两张卡分别统计。独立[判断费用诊断](../kda_r8_diagnostics_20261221_1715/)不进入正式时钟。

### 在仓库根目录做 CPU 预检

使用 Python 3.11 或更新版本及 NumPy，保留断言。下面的动作测试只用合成输入，历史时钟取自 P4.1/P4.2 已发布数据。环境占位符仅用于导入私有运行目录工具。

```bash
src=deployment_variants/20261221/kda_r8_p43_p44_20261221_1515
E4=. Y=. FZ=. AZ=. python3 -B "$src/reference.py"
python3 -B "$src/kda_r8_one_read.py" .
# 安装 PyTorch 后可额外检查决策边界及平局
python3 -B "$src/kda_r8_one_read.py" . --test-torch
```

当前决策图对 15 项熵显式求和再除以 15，避免已观测到的运行时无维度均值算子差异。`test_head.py` 提供独立验证。`reprice.sh` 仅保留用于追溯首次失败的恢复过程，依赖当时的备份和目录状态。新部署和正常断点恢复均不运行它。

## 已部署私有运行

在授权机本次私有目录中执行。先查状态，任何时候都不重复开同一作业。恢复只使用相同源文件、相同权重和配置。完整运行成功后可再次只读复核，脱敏汇总按原有整数时钟重新导出。

```bash
bash run.sh status
# 确认任务中断后再恢复
bash run.sh resume
# 两卡完成后才可执行以下两个命令
bash run.sh verify
bash run.sh report
```

## 新建私有复现

从完整仓库根目录执行下列命令。需要与原部署一致的已授权环境、用户本人保存的 P4.2 完整目录、A1、FastMTP 与依赖，不能仅用公开素材重建概率。PRIVATE_PARENT 取私有目录的绝对路径。新目录必须与 P4.2 并列，沿用其环境和两张卡的设备授权。先完成历史复算。保持前序数据只读，不在共享运行时原地打补丁。

```bash
set -euo pipefail
umask 077
python3 -B deployment_variants/20261221/verify_release.py
code=deployment_variants/20261221/kda_r8_p43_p44_20261221_1515
: "${PRIVATE_PARENT:?authorized private parent required}"
old="$PRIVATE_PARENT/kda_r8_p41_p42_20261221_0949"
new="$PRIVATE_PARENT/kda_r8_p43_p44_$(date -u +%Y%m%d_%H%M%S)"
mkdir "$new"
mkdir "$new"/{pre,public,ops,logs,code}
cp "$code"/*.py "$code"/*.sh "$code"/*.sha "$new/"
cd "$new"
source env4.sh
(cd "$P2_TARGET" && sha256sum -c "$old/pre/checks.sha") >pre/checks.log
printf '0\n' > pre/weights.rc
sha256sum "$R8" > pre/weight.sha
test -f "$old/public/verification.json"
(cd "$old" && source env4.sh && "$PY" -B independent4.py) > logs/history.log
printf '0\n' > ops/history.rc
sha256sum train43.py >ops/fit_ready
sha256sum finish.py analysis43.py report43.py independent.py recompute.py >ops/report_ready
bash run.sh start
bash run.sh status
```

工作目录的 env4.sh 用于运行时依赖注入，不能在公共仓库根目录作为服务环境加载。prepare.py 逐个核对旧部署 sources.json，adapt.py 仅修改新副本。driver.py、parent4.py 使用 tmux、flock、UUID、PID 和物理设备采样。每卡一条独立 TP1 流程。主卡执行 price、panel、naturalA，复核卡执行 cal、gateB、naturalB。初始图编译、预热和诊断不计正式时钟。两个预备文件只表示拟合与报告程序已就绪，实验是否完成以各阶段收据和独立核验为准。

## 实现和复算

- reference.py 定义独立动作语义。device43.py 按已见前缀在 CUDA Graph 内计算生存概率、校准、效用和继续价值，设备只回传一个锁页整数。Q23 仅使用历史 C3 的前两头。新控制器从首枚开始，k 与 b 分别表示最终草稿数与下次观察跨度。每步图一次只生成一枚，不做额外候选。
- train43.py 缓存按题互斥的内层基础头，计算交叉预测、题等权 Platt 校准、逐深度价格和反向拟合。cost4.py 保持同一快照、相同接受状态和同一段边界。每道题第一个起点还测首判和额外判断费用。这些测费轨迹不会传给在线决策器。
- evaluate4.py 逐请求进行 A1 核对。finish.py 从私有时钟、逐轮日志和退出记录提取脱敏记录。analysis43.py 验证训练账本。recompute.py 从整数计时重算主要表格，independent.py 用另一实现核验逐轮动作、整题分组和 10,000 次区间。需要 Python 3.11 以上与 NumPy。复算建议在临时副本操作，避免改动交付的校验和。

```bash
src=deployment_variants/20261221/kda_r8_p43_p44_20261221_1515
# 传入完整且已核验的导出目录。此次提交不含本轮数据。
res="${P43_EXPORT:?set path to completed public export}"
python3 -B "$src/independent.py" "$res"
tmp=$(mktemp -d)
cp -R "$res/." "$tmp/"
python3 -B "$src/recompute.py" "$tmp"
python3 -B "$src/independent.py" "$tmp"
python3 -B "$src/report43.py" "$tmp"
```

未分发逐 token 内容、模型、概率与特征。独立公开复算能检查完整导出表的统计关系，无法独自重建模型输出或拟合。所有结果限于这批已曝光开发题。
