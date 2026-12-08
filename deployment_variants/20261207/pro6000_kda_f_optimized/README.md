# Ling 2K 目标引导草稿的批量快路径

使用单张 RTX PRO 6000 Blackwell Server Edition、TP1、vLLM 0.30.0 和 TileLang 0.1.12。B、旧 F、新 F 共用 Ling 的原 MLA MTP、三步草拟、完整目标 KV、四位置目标验证和作者 rank-4 物理 INT8 W16。新 F 复用分组 MLA 分页索引与三个草稿 CUDA Graph。每次生成期刷新只读取一次目标分页 K，保留逐查询头的完整因果归一化和原版尾块形状。初选继续使用原来的 64 个草稿观测 query。

正式计时沿用 [batch 64 冻结输入和计时](../../../results/pro6000_batch64/README.md)。每组完成 64 个满批解码轮。计时分子为实际提交 token，包含目标补发 token。加载、建图、预填充和预热在计时外。四位置验证和真实刷新都在计时内。用逐轮同输入比值计算加速。各路径自然贪心推进，计时中的每请求推进长度可能不同。

## 复现

在原 PRO 6000 部署上执行。将这个目录放在历史 batch 64 运行的 `source/` 同层结构下，复用其中的 `pro6000_batch64`、`pro6000_vllm_lq` 和 `pro6000_vllm_lq_fast_f`。历史运行均只读。

```bash
batch64=run/pro6000_batch64_20261207
graph=run/pro6000_vllm_lq_fast_f_20261207
out=run/pro6000_kda_f_optimized_20261207
base=$PRO6000_ASSETS
task="$out/source/pro6000_kda_f_optimized"
mkdir -p "$out/source"
cp -a "$batch64/source/"{pro6000_batch64,pro6000_vllm_lq,pro6000_vllm_lq_fast_f} "$out/source/"
cp -a deployment_variants/20261207/pro6000_kda_f_optimized "$out/source/"
```

固定前缀分析记录 Graph 和 eager 的实际输出、原分页 KV 和选位。连续三阶段的标量对照从同一个已接受历史出发，只在产生第 49 轮候选的那一轮替换草稿注意力。W16 夹具独立验证各候选状态和回滚后续算。每个用作准入的目录含实际命令退出码 `exit.json`。

```bash
fixed="$out/qualification/repro-fixed"
rollback="$out/qualification/repro-rollback"
chains="$out/qualification/repro-chains"
refresh="$out/qualification/repro-refresh"
control="$out/qualification/repro-refresh-control"

run_proof() {
  local receipt=$1
  shift
  test ! -e "$receipt" || return 1
  local rc=0
  bash "$task/launch.sh" "$out" "$@" || rc=$?
  mkdir -p "$receipt"
  printf '{"returncode":%s}\n' "$rc" > "$receipt/exit.json"
  return "$rc"
}

run_proof "$fixed" fixed-round --prior "$graph" --out "$fixed"
run_proof "$rollback" rollback --out "$rollback/gpu.json"
for mode in original grouped scalar_chain; do
  run_proof "$chains/$mode" trace-chain --prior "$graph" --mode "$mode" --out "$chains/$mode"
done
for length in 4096 8192; do
  run_proof "$refresh/$length" check-refresh --batch 2 --repeat 0 --length "$length" --out "$refresh/$length"
  run_proof "$control/$length" check-refresh-control --batch 2 --repeat 0 --length "$length" --out "$control/$length"
done
bash "$task/launch.sh" "$out" formal \
  --prior-batch64 "$batch64" --prior-graph "$graph" --fixed "$fixed" \
  --rollback "$rollback" --chains "$chains" --refresh "$refresh" --refresh-control "$control"
python3 -B "$task/paired.py" "$out" report
```

每次正式尝试在独立目录保存原始状态、KV、Graph 和退出证据。在相同目录续跑时重新校验已完成结果，可用 `--retry-failed` 单独补已诊断的失败。诊断计时和正式计时保存在不同目录。`timing.csv`、`paired.jsonl` 和 `summary.json` 可由成功运行的收据复算。
