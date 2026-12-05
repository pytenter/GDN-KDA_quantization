# Ling-3.0-tiny 的 1,024 草稿 KV 补测

本目录是 [上一轮九组实验](../kda_draft_budget_ablation/README.md) 的补测覆盖层。三个配置使用同一张 RTX 4090、同一份 32K 提示、原版 LeapQuant rank-4 INT8 W16 和相同的 NEXTN 验证。两个动态策略保留最近 512 个位置，再选 4 个完整的 128-token 旧块。打分仍在完整历史上归一化。其余运行参数沿用上一轮。

## GPU 复现

先将上一轮部署目录复制到独立输出目录，再覆盖本轮文件。清除新输出目录中从模板复制来的旧任务清单。

```bash
base=deployment_variants/20261205/kda_draft_budget_ablation
extra=deployment_variants/20261205/kda_draft_budget_1024
mkdir "$new_run"
cp -a "$base/." "$new_run/"
mv "$new_run/jobs" "$new_run/jobs.previous"
cp -a "$extra/." "$new_run/"
cd "$new_run"
bash drive.sh
```

依赖和环境变量见[上一轮部署说明](../kda_draft_budget_ablation/README.md)。同一版本的冻结运行资产和提示须在站点准备。三轮任务清单指定了每道提示的配置顺序，所有计时都使用同一 RTX 4090。实际读取索引、两个刷新组初选一致性以及目标引导 query 来源在正式计时前核对。

## 实验文件与复算

在跑完的本地实验副本中提取收据并和原始九组配对：

```bash
python3 extract.py . > receipts.json
python3 collect_1024.py /path/to/previous/nine-configuration-run
python3 report_1024.py
```

原始收据含输出 token，由实验环境保存。[公开结果](../../../results/kda_draft_budget_1024/README.md)提供合并实验表、脱敏计时与分叉位置，并附可在 CPU 上运行的核验脚本。
