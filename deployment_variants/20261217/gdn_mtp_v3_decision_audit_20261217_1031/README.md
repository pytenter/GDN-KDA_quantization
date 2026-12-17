# Qwen3.5-9B 原生 MTP 决策实验

[中文报告](../../../results/gdn_mtp_v3_decision_audit_20261217_1031/REPORT.md) · [冻结协议](PROTOCOL.md) · [实跑配置](../../../results/gdn_mtp_v3_decision_audit_20261217_1031/run_manifest.json) · [复算说明](REPRODUCE.md)

在已曝光的 SPEED-Bench 高熵开发题上检验 Utility-v3 的决策规则。32K、8K 各 32 题，两张普通 RTX 4090 独立运行，TP1、batch 1。候选深度为 1 至 15，使用原生 NEXTN、FP32 GDN、完整历史、32 槽 ReplaySSM。保留自然 EOS，最多生成 4,096 个 token。两档都没有使用独立留出题。

## 无 GPU 复算

在仓库根目录执行，需要 Python 3.11 以上和 NumPy。脚本检查 28 个任务的记录、64 个输入标识、1,488 个实际自然请求和 74,270 条分支计时，在临时目录重建 35 张统计表和报告。折外选择复用同一动作的自然结果，合计 1,536 个逻辑请求。

```bash
ID=gdn_mtp_v3_decision_audit_20261217_1031
D=deployment_variants/20261217/$ID
R=results/$ID
python3 -B "$R/verify_public.py" "$R"
# 以下命令使用 GNU sha256sum 检查源码与结果
(cd "$D" && sha256sum --quiet -c SHA256SUMS)
(cd "$R" && sha256sum --quiet -c SHA256SUMS)
```

## 方法和证据

| 研究问题 | 代码与数据 |
|---|---|
| 如何冻结方法与四折划分 | [历史核对](p0.py)、[参数冻结](freeze.py)、[方法](../../../results/gdn_mtp_v3_decision_audit_20261217_1031/methods.json)、[折号](../../../results/gdn_mtp_v3_decision_audit_20261217_1031/folds.json) |
| 哪一步决定追加草稿 | [在线控制器](src/live.py)、[参考判定](src/reference.py)、[实际推理](src/online3.py) |
| 如何让各方法从同一状态开始 | [同前缀分支](src/fork_live.py)、[CPU 动作测试](tests.py)、[回滚和分支核验](study.py) |
| 怎样续跑及保存结果 | [调度器](driver-v2.py)、[启动器](run-v2.sh)、[恢复入口](resume-v2.sh)、[收据检查](finalize.py) |
| 自然吞吐、同前缀与预算如何统计 | [提取](extract.py)、[诊断](stats_extra.py)、[复算](summarize.py)、[逐题结果](../../../results/gdn_mtp_v3_decision_audit_20261217_1031/prompt_pairs.csv) |

## 部署版本

[上一轮代码](../../20261216/gdn_mtp_v3_multiref_20261216_2140/README.md) 的公开提交为 `0daa458440ec05e6823bcab3e932e925608a8c5d`。本目录的 [src](src/) 只放四个有实验逻辑变更的文件，其余依赖沿用上一轮。下列命令在临时目录验证 [补丁](implementation.patch) 可从该版还原这四个实跑文件。需要完整的 Git 历史。

```bash
base=0daa458440ec05e6823bcab3e932e925608a8c5d
prev=deployment_variants/20261216/gdn_mtp_v3_multiref_20261216_2140
tmp=$(mktemp -d)
git archive "$base" "$prev/src" | tar -x -C "$tmp"
patchfile="$PWD/$D/implementation.patch"
(cd "$tmp/$prev" && git apply "$patchfile")
for f in fork_live.py live.py online3.py reference.py; do
  cmp "$D/src/$f" "$tmp/$prev/src/$f" || exit 1
done
```

[版本映射](source_map.json) 保留原始源码摘要和公开副本差异。[冻结清单](../../../results/gdn_mtp_v3_decision_audit_20261217_1031/hashes.json) 和 [启动修复补丁](panel-v2.patch) 对应实跑环境。第一次短测在读取旧记录时退出，未生成任何样本。正式运行使用第二版启动器的子目录映射。两次失败及恢复记录见 [failures.csv](../../../results/gdn_mtp_v3_decision_audit_20261217_1031/failures.csv)。

## 持有原始材料时重跑

全量 GPU 复现需要原来的 98 个部署源文件、私有提示和历史收据、训练侧预测器、同版模型及 SGLang 环境。请在独立副本中执行 [完整步骤](REPRODUCE.md)。历史 P1_raw.csv 和 P3_raw.csv 的公开副本使用 gzip，若使用私有重放脚本，需先在独立副本中解压并准备原归档。已有测量目录保留原清单。

公开启动器从环境变量 `GDN_DEPLOY_ROOT` 读取含 ops、models 和 src/env_gpu.sh 的部署根目录，仍使用与旧版相同的逐卡互斥锁。传输脚本需要已认证的 `SS` 和指向远端本轮目录的 `GDN_REMOTE_RUN`。仅使用未压缩的完整原始收据执行私有复核。公开版的 controller-v2.sha256 已根据路径调整重新计算。新部署的 frozen.sha256 由 stage.py 生成，不能用它替换历史实测清单。公开复算无需这些环境变量、原题、完整输出、张量或控制器权重。
