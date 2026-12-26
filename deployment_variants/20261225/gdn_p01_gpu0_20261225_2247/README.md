# P0-1 单卡动态选深机制实验代码

[结果与报告](../../../results/gdn_p01_gpu0_20261225_2247/) · [正式及辅助任务队列](jobs.csv) · [资格队列](qualification.csv) · [开发题索引](panel.csv)

基于 `d212a163265c71e4757d1772ff93dac642b896c9`。本目录保存 GPU 0 上运行的增量代码、审计修订、打包及进度脚本。开发题单来自已公开的 [SPEED 选择清单](../../../results/gdn_tau40_4bench_20261224_1953/speed/selection.csv)。704 条任务和 72 条资格队列由 `plan01.py` 重建，SHA-256 分别匹配原协议的 `jobs`、`qualification`。

## 无 GPU 复核

在本目录用 Python 3.10+ 和 NumPy 执行。第一项检查分折、置换、动作、尾部与恢复。第二项从已发布的逐轮记录复算统计和表格。

```bash
set -eu
sha256sum -c CHECKSUMS.sha256
python3 -B code/core.py
cd ../../../results/gdn_p01_gpu0_20261225_2247/P01_GPU0_Results
sha256sum -c CHECKSUMS.sha256
python3 -B recompute.py
```

## 授权环境内的实现

- `code/patch.py` 根据 Pilot 引擎源文件摘要应用适配，`code/online3.patch` 留存对应差异。`branches.py` 用于资格检查。
- `code/plan01.py` 验证 r2、Pilot、四基准开发输入、权重和冻结控制器。`code/core.py` 定义题内置换、跨折计划、控制动作与复核规则。
- 服务器端需准备独立的运行副本、私有部署树、缓存、输入、共享 GPU 0 锁以及原始环境清单。`PRE`、`PILOT`、`P4`、`P01_UUID`、`P01_SHARED_GPU0_LOCK` 和单卡可见性由授权环境提供。单独克隆仓库可复算公开结果，完整推理还依赖上述私有材料。
- `bash code/start.sh` 在准备好的副本中启动 `drive.py`，由 `worker.sh` 分阶段执行。审计及打包前需要现场核准的 `ops/audit.ready` 和 `ops/package.ready`。监控见 `ops/status.py`、`ops/estimate.py` 与 `ops/offline_watch.sh`。
- `code/audit01.py` 是计时前修订的审计程序，差异和原因在 `ops/audit_fix.patch`、`ops/correction.txt`。`code/package.py` 负责脱敏归档及独立复算。

公开的两个 shell 脚本按实验打包规则去掉解释器行，启动脚本用变量表示共享锁。归档脚本也将该锁位置改为环境变量。原始协议摘要指向授权机的执行副本，公开文件由本目录校验清单覆盖。模型权重、实际设备标识、输入文本、原始 token 和私有日志均不随代码分发。
