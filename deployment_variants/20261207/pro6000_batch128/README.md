# PRO 6000 · GDN / KDA 4K、8K batch 128

同一张 RTX PRO 6000 Blackwell Server Edition，TP1。实测 128 请求的整卡纯解码吞吐。每次计时覆盖 64 个满批引擎轮，分子为实际提交的输出 token。普通解码、完整草稿 NEXTN 和 2K 目标引导 NEXTN 各测 FP32 与作者 rank-4 INT8 W16，每个测速点三轮。固定轮数忽略 EOS。计时含投机验证、状态写回和生成期刷新，排除预填充、预热与捕图。

GDN 的投机目标验证使用 16 路分组 split-KV。KDA 的投机目标验证使用四位置 TRITON_MLA，两组 F 均启用采样行草稿 CUDA Graph 和 GPU 批量目标引导刷新。在 8K 的真实 batch 128 上先做同状态选位、草稿与接受的核验。GDN 8K 两个 F 可以复用经过源码、输入哈希、显存池和收据核对的三轮同口径记录。

## 复现

```bash
run=./run
out="$run/pro6000_batch128_repro"
python3 -B deployment_variants/20261207/pro6000_batch128/prepare.py "$out" \
  "$run/pro6000_batch64_20261207/source" "$run/pro6000_kda_fp_f_batched_20261207/source"
task="$out/source/pro6000_batch128"
bash "$task/launch.sh" "$out" --reuse "$run/pro6000_gdn_f_capacity_20261207"
python3 -B "$task/suite.py" "$out" --report
```

计时和资格核验分别保存在 `cases/` 和 `qualification/`。逐轮计时为 `timing.csv`，同轮配对为 `paired.jsonl`。已核验的记录支持续跑，使用 `--retry-failed` 才会追加失败点的尝试。
