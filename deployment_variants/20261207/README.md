# PRO 6000 与长序列实验源码

PRO 6000 的 vLLM 版本为 0.30.0，作者 LeapQuant 固定在 cd137e74928ce7284aef087233a390360d3ff073，TileLang 为 0.1.12。
复跑前将已验证的权重、MTP、引擎和冻结输入放入对应资产目录，并为卡绑定填写本机 UUID。
原始测量版本及公开副本的哈希见 [发布记录](../../results/release-20261208-provenance.json)。

```bash
export PRO6000_ASSETS=/srv/pro6000-assets
export PRO6000_GPU_UUID="$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)"
```

- [vLLM GDN/KDA 4K 与 8K](pro6000_vllm_lq/README.md) · [batch 64](pro6000_batch64/README.md) · [batch 128](pro6000_batch128/README.md)
- [GDN 同前缀回放](pro6000_gdn_mtp_split/README.md) · [KDA 批量刷新](pro6000_kda_batched_refresh/README.md)
- [SGLang 长历史参考源码](pro6000_sglang_reference/) · [双 4090 的 RULER 草稿预算入口](ruler_128k_dual_budget/README.md)

SGLang 参考源码对应 GDN 及 KDA 的原运行源码。RULER 入口放回独立运行目录，配合冻结输入与配置。其启动脚本分别从 RULER_GDN_GPU_UUID 和 RULER_KDA_GPU_UUID 读取卡绑定。

[对应的实验记录](../../results/release-20261208.md)
