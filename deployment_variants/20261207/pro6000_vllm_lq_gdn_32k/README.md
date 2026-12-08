# PRO 6000 上的 GDN 32K 三路测速

沿用 8K 实验的 Qwen3.5-9B 权重、MTP、vLLM 0.30.0、TileLang 0.1.12、作者 LeapQuant rank-4 INT8 W16 和 CUDA Graph。使用原始冻结清单中相同的前 32 个题号和 Qwen 生成模板结尾，把前缀延长至精确 32,768 token。脚本验证归档输入和复原的 8K 输入哈希，再记录本轮每条 32K 输入的哈希。

从 PRO 6000 上的仓库根目录运行。

```bash
run="$PWD/run/pro6000_gdn_32k_refresh_20261207"
(
  rc=0
  bash deployment_variants/20261207/pro6000_vllm_lq_gdn_32k/launch.sh "$run" || rc=$?
  printf '%s\n' "$rc" > "$run/logs/formal.exit"
  exit "$rc"
)
```

先对两版 F 做真实双请求核验，比较逐轮提交和接受长度，并逐次与旧排名核对刷新选块。随后在相同卡上交错计时完整草稿 B、共享 KV 2K F、共享 KV 加一次扫描刷新 2K F。每组计时三次，每次 64 个满批解码轮，分子为实际提交的输出 token。权重加载、编译、prefill 和预热在计时段外，运行中的实际刷新和 W16 写回在计时段内。收据保留逐请求实际计时起点、输出 token 数与哈希。
