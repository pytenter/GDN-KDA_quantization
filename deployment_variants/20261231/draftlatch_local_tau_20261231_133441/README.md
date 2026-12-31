# DraftLatch LocalTau · 9B / 4B 两阶段 τ 扫描代码

[结果归档](../../../results/draftlatch_local_tau_20261231_133441/) · [中文报告](../../../results/draftlatch_local_tau_20261231_133441/REPORT.zh.md) · [补充调度与校验](../../../results/draftlatch_local_tau_20261231_133441/validation/)

2026 年 12 月 31 日在两张普通 RTX 4090 上执行 fast。每卡独立 TP1、batch 1。single104 使用已见的 F1b 历史，读原始 m+2 列，严格大于 τ 才继续。最大深度 15，m=14 直接补到 15。保留 FP32 GDN、ReplaySSM 32 槽、原生 NEXTN、完整 BF16 KV、32 路 Split-KV 和 CUDA Graph。无新增训练。

## 在公开检出中复算

从仓库根目录执行以下命令。仅需 Python 3.10+ 与 NumPy，原统计版本为 2.3.5。运行脚本会在临时目录解包，核对源码、归档和配对统计，没有网络请求或 GPU 任务。

```bash
python3 -B deployment_variants/20261231/draftlatch_local_tau_20261231_133441/verify_release.py
```

公开记录足以核对 4,736 条正式记录的配对、分卡、题数、轮数、两阶段排名、点估计、区间和稳定性。原始逐 token 比对、设备身份与逐轮轨迹核验需要授权环境，公开包保留了验收摘要。

## 实际执行版本

- [LocalTau](LocalTau/) 保存随包 18 个原始脚本和变量模板，按 [原包清单](PRIVATE_KIT.sha256) 逐文件比对。该清单记录完整私有包的文件摘要。公开检出使用本目录的 verify_release.py 验证可公开部分。
- [控制器](LocalTau/controller104.py)、[分组](LocalTau/grid.py)、[队列与审计](LocalTau/suite.py)、[引擎执行](LocalTau/worker.py)、[统计](LocalTau/report.py) 和 [点估计复核](LocalTau/verify_points.py) 对应冻结版本。full 分支仅做包内 CPU 自检，本批所有正式结果均来自 fast。
- 补充代码随原结果包一起保存。[shared4.py](../../../results/draftlatch_local_tau_20261231_133441/validation/shared4.py) 和 [shared4ret.py](../../../results/draftlatch_local_tau_20261231_133441/validation/shared4ret.py) 在调度器退出后接续未启动的 4B 组。4B 经授权允许共卡，9B 继续等待独占。共享期间的负载会影响比较，详见报告。
- [MT 第二轮核验](../../../results/draftlatch_local_tau_20261231_133441/validation/mtfix/revalidate.py) 用本批同卡 A1 的第一轮完整输出和冻结消息重建第二轮 token。原始审核器对 MT 第二轮也要求等于历史长度，首次在 F00010 报错。补充校验只更新第二轮期望长度的来源，并检查序列、绑定和摘要。原始审核文件保留，单独运行原版 score 可能重现该错误。
- [独立审计](../../../results/draftlatch_local_tau_20261231_133441/validation/verify_local.py) 在授权环境中读取完成的结果，核对轨迹和遥测，生成脱敏明细。该脚本包含本批的固定计数。

## 需要私有材料的步骤

原运行包 DraftLatch_Local4090.zip 的 SHA-256 为 `40362fe0920d7d80d38ac5471687cfe6211ca323ae7102c461ad66342e809e9b`。授权复现者使用原始完整包的题单、队列与校验清单，另备 r2 部署、模型、冻结头、初始化文件和本地输入缓存。示例 [site.env.example](LocalTau/site.env.example) 仅含占位配置。工作副本的 LocalTau 与 validation 下的 mtfix、调度脚本为同级，site.env 置于 LocalTau 之外。原始题号、输入映射、机器配置及运行回执留在私有环境。公开代码不具备单独启动推理的私有依赖。
