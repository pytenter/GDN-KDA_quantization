# KDA batch 64 的 FP32-F 与 LeapQuant-F 配对

在同一张 RTX PRO 6000 上重测 Ling-3.0-tiny。两组共用采样行草稿、三段草稿 CUDA Graph、四位置目标验证和 GPU 批量刷新。草稿可读 2,048 个历史位置，目标验证读取完整历史。FP32-F 使用 vLLM 原生 FP32 递归状态。LeapQuant-F 使用作者 rank-4 INT8 状态及 W16 写回。

`precision.patch` 为已通过核验的批量刷新运行器增加目标状态选项。每档先在真实 batch 64 下比较同一实时状态上的逐请求与批量选位，再比较草稿 logits、物理 KV 索引、接受长度和实际提交 token。正式计时采用相同的冻结输入，每轮 64 个满批解码步。计入各验证轮实际提交的 token。

## 复现

从保存上一轮批量 F 源码和冻结输入的服务器执行。新目录保存源码、校验哈希和所有计时。

```bash
prior=run/pro6000_kda_batched_refresh_20261207
out=run/pro6000_kda_fp_f_batched_repro
mkdir -p "$out/source"
cp -a "$prior/source/." "$out/source/"
cp -a deployment_variants/20261207/pro6000_kda_fp_f_batched "$out/source/"
out=$(cd "$out" && pwd)
prior=$(cd "$prior" && pwd)
task="$out/source/pro6000_kda_fp_f_batched"
patch --batch --fuzz=0 -d "$out/source" -p1 < "$task/precision.patch"
(cd "$out/source" && find . -type f ! -name '._*' \( -name '*.py' -o -name '*.sh' -o -name '*.patch' \) -print0 |
  sort -z | xargs -0 sha256sum > "$out/sources.sha256")
bash "$task/launch.sh" "$out" "$prior"
python3 -B "$task/retest.py" "$out" --report
```

`qualification.json` 记录数值核验。正式结果见 `timing.csv`、`paired.jsonl` 和 `summary.json`。每轮保留输入、输出哈希和真实执行路径收据。计时失败的项目可用 `--retry-failed` 追加尝试，已通过的同协议记录继续使用。
