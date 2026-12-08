# PRO 6000 · 两模型 8K 满批上限探测

从已核验的 batch 128、8K 六组记录开始，按真实调度器的每请求块需求和设备池布局扩大并发。短探测核对实际的 CUDA Graph 捕获形状、块数与显存。候选档的吞吐来自完成整批 prefill 并连续跑满 64 轮的正式收据。最大档每组计时一次，同时记录下一档触发的容量限制。

KDA 在 batch 超过冻结题单长度时，按原顺序重复提示，给每个请求独立 ID、KV、递归状态与提交游标。输入哈希和重复映射写入 manifest。目标与草稿模型、状态实现、刷新、计时和停止规则沿用 batch 128。

```bash
run=./run
reference="$run/pro6000_batch128_20261207"
out="$run/pro6000_8k_max_batch_repro"
mkdir -p "$out/source"
cp -a "$reference/source/." "$out/source/"
cp -a deployment_variants/20261207/pro6000_8k_max_batch "$out/source/"
(cd "$out/source" && find . -type f \( -name '*.py' -o -name '*.sh' \) -print0 |
  sort -z | xargs -0 sha256sum > "$out/sources.sha256")
bash "$out/source/pro6000_8k_max_batch/launch.sh" "$out" "$reference"
```

每个模型各自记录 `index.jsonl`、`summary.json` 和 `timing.csv`。短探测只计容量收据，六组全部跑满的档位才进入吞吐表。
