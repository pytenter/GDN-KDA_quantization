# Qwen3.5-9B 同前缀 MTP 深度回放

运行在上海租机的普通 RTX 4090。参考轨迹来自此前固定深度扫描的 k=3、repeat 0。先核验原始退出收据、冻结提示和 token 哈希，再从真实目标验证轮的边界冻结每题八个内部位置与一个结束附近位置。正式回放连续生成原轨迹，逐题核对完整输出和停止原因。

同一进程共享模型权重和 KV 池，预先捕获 k=3～7 的真实形状。调用 SGLang 现有的静态形状构建及切换入口，在线选择器保持关闭。候选分支在批处理器实际调用 NEXTN 之前还原状态，沿用原提案、验证、接受、ReplaySSM 提交与 MTP 延伸。联合保留 16 槽 FP32 ReplaySSM 的 checkpoint、卷积状态、环记录、游标、待合并标记和两侧候选 KV 槽。公共历史由原请求持有。资格阶段对目标与草稿的完整历史 KV 做逐前缀 SHA256 核对，正式阶段核对实际页表与各层抽样 KV。更宽分支需要的 KV 预留在被计时的区域之前完成。

原始候选在同一份前缀上用统一的八位置目标验证再次评分。较短链只使用真实候选的因果前缀与对应目标补发 token。保存独立的实际路径和参考接受判定。三次原生形状的墙钟计时排除恢复、切换、同步前的等待、暖机和诊断。墙钟覆盖原生 NEXTN worker 的提案、验证、接受、提交和草稿延伸。流式发送和 scheduler 的轮间推进使用原路径，在计时区域外。

## 复跑

在具有原权重、冻题、SGLang 运行时和经核验 k=3 归档的上海主机上准备独立目录。以下命令按原主机的工作区布局编写。把本目录的源码同步到该主机的 `src`，保留归档只读。

```bash
prior=${GDN_RUNS:?Set GDN_RUNS}/gdn-mtp-depth-scan-20261212
root=${GDN_RUNS:?Set GDN_RUNS}/gdn-mtp-paired-replay-new
src=/path/to/GDN-KDA_quantization/deployment_variants/20261212/gdn_mtp_paired_replay
mkdir -p "$root"/{source,results,ops,logs,cache}
cd "$root"
for name in inputs models runtime; do ln -s "$prior/$name" "$name"; done
cp "$prior"/source/{runner.py,attention.py,launch.sh} source/
cp "$src"/{prepare.py,draft_grouped.py,replay.py,entry.py,run.sh,summarize.py,report.py} source/
sha256sum -c "$prior/ops/frozen-inputs.sha256" "$prior/ops/runtime-sources.sha256"
python3 -B source/prepare.py "$prior" plan.json
sha256sum source/* plan.json > ops/formal-sources.sha256
export MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU}
bash source/run.sh qual
bash source/run.sh formal
python3 -B source/summarize.py "$PWD"
python3 -B source/report.py "$PWD"
```

正式目录里的逐题收据绑定原始前缀 JSON 的 SHA256。中断后用同一命令重启，已核验的完整题跳过。生成留在 `results/formal`，数据清单为 `plan.json`，可复算的三份 CSV 与 Markdown 报告在 `analysis-formal/`。

对每个前缀单独选择深度的离线 oracle 以整批真实提交量 / 整批墙钟为目标。Dinkelbach 迭代用 `提交量 − 当前吞吐 × 耗时` 为每个前缀选档，然后更新全批吞吐。提示级的对照把同题前缀作为一个组选同一档。按原题整体重采样，另外用两次计时选档、一次计时验证，以估计时间波动的影响。
