# PRO 6000 上 GDN B 的同前缀拒稿归因

复用正式 32K 的 32 条输入、TP1、完整草稿、三步 NEXTN、greedy、目标完整历史与 16 路分组 split-KV。FP32 组沿用原生递归状态，LeapQuant 组沿用经过核验的 rank-4 INT8 W16 共享检查点路径。保留 CUDA Graph。采集排除了性能结论，拒稿记录使用 GPU 真实验收器的原始返回。

1. 归档一次 FP32-B 自由生成的真实 continuation。下一步仍用固定原始 32K 输入完成 prefill，随后把归档 token 逐个送入正常 decode，经过实际的递归状态读取和 W16 写回。
2. 每次验证先记录真实候选、验证器的原始 logits top-1、分差和原始接受长度，再把实际提交限制为归档中的下一个 token。在原有接受掩码路径中回滚其余验证位置。两种精度走完全相同的已提交前缀，分别产生三枚原生 MTP 草稿。
3. 重放相同前缀时把另一种精度产生的候选提交给目标验证，得到 FP32/LQ 目标 × FP32/LQ 草稿四个组合。用 GPU 验证元数据核对真正读入的候选链。汇总要求同一提示、同一长度、同一完整前缀哈希，以及同一草稿的候选链一致。

表中每轮可提交量为原始验收接受数加 1。为了对齐后续前缀，诊断运行实际只提交 1 个 token。草稿来源代表该目标精度下的整条 MTP 路径，包含输入隐藏状态与此前的草稿 KV 历史。目标侧与草稿侧贡献分别取两种另一侧设置下的差值平均。自由生成可能访问不同前缀，正式吞吐的差距另列。

```bash
run="$PWD/run/pro6000_gdn_acceptance_20261207"
mkdir -p "$run/source"
cp -a deployment_variants/20261207/pro6000_* "$run/source/"
bash "$run/source/pro6000_gdn_acceptance/launch.sh" "$run"
```

逐条记录在四组的 `acceptance.jsonl`。 `summary.json` 从逐条记录复算四组接受深度、目标和草稿贡献、首拒位置、同一前缀下的目标与草稿差异，以及由生成位置推算的 W16 阶段。可单独执行 `aggregate.py` 核对已归档收据。
