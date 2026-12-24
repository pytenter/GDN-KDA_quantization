# TAU40 双卡复核 · 2026-12-24

[实验报告](../../../results/gdn_tau40_p1p2_20261224_1040/REPORT.md) · [运行时源码](../../../results/gdn_tau40_p1p2_20261224_1040/src/) · [冻结的六个深度](../../../results/gdn_tau40_p1p2_20261224_1040/fixed.lock.json)

两张 RTX 4090 独立执行 TP1、batch 1。P1 在 80 道题或对话上扫描原生 Fixed-1～15。两卡合并后，按总解码 token 数除以总解码时间选深，完全并列时取较小的 k。P2 在预先锁定的另 320 道题或对话上复测八种方法。两轮均保留完整 KV、FP32 ReplaySSM、原生 MTP 和原有数值修复。

## 公开复算

在仓库根目录运行。只需要 Python 3.11 或 3.12 和 NumPy，建议使用 NumPy 2.x。自测使用合成 ID，正式复算读取脱敏的请求、流式包和逐轮计数。两条命令均不访问 GPU。

```bash
R=results/gdn_tau40_p1p2_20261224_1040
python3 -B "$R/src/selftest.py" --pilot deployment_variants/20261223/gdn_tau40_cross_task_20261223_2145
OPENBLAS_NUM_THREADS=1 python3 -B "$R/src/recompute.py"
```

[plan.py](../../../results/gdn_tau40_p1p2_20261224_1040/src/plan.py) 生成两阶段队列并冻结深度。[site_run.py](../../../results/gdn_tau40_p1p2_20261224_1040/src/site_run.py) 在独立目录适配 [8903936 的先导部署](../../20261223/gdn_tau40_cross_task_20261223_2145/)，核对权重、原生执行图和同卡 AR 输出。[score.py](../../../results/gdn_tau40_p1p2_20261224_1040/src/score.py) 计算配对区间，[recheck.py](../../../results/gdn_tau40_p1p2_20261224_1040/src/recheck.py) 从分项计数独立复算。两个阶段目录中的 deployment.patch 记录实际部署差异。归档保留了原始源码摘要，stage.sh 是发布时新增的目录恢复工具。

## 已授权 GPU 环境复跑

仅在具备原运行时、模型、先导两次私有回执、原 P2 权重清单和相同设备映射的环境使用。下述步骤不随公开复算执行。把 RUNROOT 设为仓库以外尚不存在的绝对路径，PRIOR_RUNS 设为以冒号连接的先导首轮和复测目录，PREVIOUS 指向包含 deploy/P2 的私有上游实验。site/env.sh 是去除本机路径的模板，读取原部署的 base.sh。请先核对其来源。

```bash
set -euo pipefail
export RUNROOT PRIOR_RUNS PREVIOUS
bash deployment_variants/20261224/gdn_tau40_p1p2_20261224_1040/stage.sh "$RUNROOT"
cd "$RUNROOT"
source site/env.sh
# 将 design.json 列出的三份固定版本源文件放在 $CACHE 中后再运行
"$PY" -B kit/plan.py prepare --root "$RUNROOT" --pilot "$PILOT" --cache "$CACHE"
PYTHONPATH="$KIT" "$PY" -B site/preflight.py
tmux new-session -d -s tau40-p1p2 -c "$RUNROOT" 'bash site/launch.sh >>site/launch.log 2>&1'
```

若原会话已结束，先检查 status、events.tsv、两张卡的进程和锁。确认没有活动工作进程后，在相同环境和目录重用最后一条命令。已有完整审计的阶段会跳过 GPU 执行。结果以阶段 audit_raw.json、independent.json 和最终 delivery.sha256 为准。仅需重新制表时，先加载 site/env.sh，再运行 `bash site/report.sh "$RUNROOT"`。私有逐 token 比对和原设备映射核验只能在授权机执行。
