# Ling R8 判断费用与单次决策诊断

本目录配合[九组主实验](../kda_r8_p43_p44_20261221_1515/)使用。该提交仅含代码。诊断使用同一份已冻结的四折模型和定价数据，独立保存，不写入主实验目录。

## 回答的问题

- `sensitivity.py` 对每个外折分别复核 D 与 D0 的继续净收益。把观察间隔 1 和 2 的新增判断费同时设为 0、50、100、200、300、500、1,000、1,500 微秒，逐档重新反向拟合。第一次判断仍按原价计。0 微秒档必须复现 D0 的折外动作。
- S1、S2、S3 分别在观察到第 1、2、3 枚后一次决定最终深度，允许从已观察数选到 15。毛收益以同前缀分段固定 3 枚为基线。它不包括新增控制开销。第 4 至第 8 枚按从首枚起连续命中计。
- `stage7.py` 在新目录内复制已核验的运行代码，使用 `core7.part` 和 `meter7.py` 生成独立探针。31 道题各取第一个合格快照，在相同最终深度、草稿分段、验证和提交下，仅改变是否额外判断。每个观察间隔都测判断后直接验证和再生成一枚后验证。
- `evaluate7.py` 分别检查无探针墙钟配对和带探针诊断，各应有 4,650 对。增量取前者的开启减关闭。后者的 GPU 判断耗时和主机等待可能重叠，不能相加或重复计入草稿时间。主实验的 GPU 时钟与这些诊断分开。

## 在原授权环境复跑

需要已核验的 P4.3/P4.4 运行目录和原有依赖。下列命令从仓库根目录执行，使用 Bash。NX 指向该私有运行目录，采用绝对路径。CPU 脚本沿用授权机的 CPU 107 亲和性设置。新实验目录必须与 NX 并列。重连时先检查状态，已初始化的目录不要重复执行 `stage7.py`。

```bash
set -euo pipefail
umask 077
: "${NX:?absolute path to the private P4.3/P4.4 directory}"
export NX
src=deployment_variants/20261221/kda_r8_diagnostics_20261221_1715
export EX="$(dirname "$NX")/kda_r8_diagnostics_$(date -u +%Y%m%d_%H%M%S)"
mkdir "$EX"
mkdir "$EX"/{pre,public,ops,logs,code}
cp "$src"/*.py "$src"/*.sh "$src"/core7.part "$EX/"
cd "$EX"
# 只在新副本中绑定部署时生成的主实验目录名
sed -i "s|/kda_r8_p43_p44_20261221_1515$|/$(basename "$NX")|" run7.sh
sha256sum "$NX"/{protocol.json,jobs.csv,bundle/models.json,bundle/ready.json,train43.py,reference.py,cost4.py,device43.py} >pre/parent.sha
python3 -B stage7.py
bash run7.sh cpu
bash run7.sh start
bash run7.sh status
```

GPU 队列检查主实验两卡的结束标记、退出码、每卡 864 份收据以及上游摘要。源文件和模型不匹配时停止。中断后在原诊断目录执行 `bash run7.sh resume`。GPU 检查全部完成后，`bash run7.sh verify` 可重新生成诊断导出。

## 复算导出表

给定完整导出目录 DIAG_EXPORT，从仓库根目录运行。脚本使用临时副本，会重建汇总、报告和校验和。若只有 CPU 数据，报告仅覆盖离线诊断。

```bash
tmp=$(mktemp -d)
cp -R "${DIAG_EXPORT:?export directory required}/." "$tmp/"
python3 -B deployment_variants/20261221/kda_r8_diagnostics_20261221_1715/report7.py "$tmp"
(cd "$tmp" && shasum -a 256 -c CHECKSUMS.sha256)
```
