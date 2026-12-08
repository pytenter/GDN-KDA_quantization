# 拆分 GDN MTP 当步隐藏向量与历史 KV

复用完整草稿 B 的 32 条精确 32,768-token 提示、2,496 个已提交前缀及 FP32 续写。目标使用 vLLM 0.30.0、真实 CUDA Graph、三枚 MTP 草稿和四位置分组 split-KV 目标验证。F 采用目标引导 2,048 历史位置，目标始终读取完整历史。LeapQuant 沿用作者 TileLang 的 rank-4 INT8 W16 路径及共享检查点验证。

每个分支在真实 proposer 首次写入候选槽前取样。交叉只替换选中请求行的 BF16 隐藏向量。保留前一阶段的草稿 KV、token ID、逻辑位置、block table、拒绝掩码、采样配置及原 MTP 权重。影子分支核验各阶段实际写入的位置，并在原生分支执行前逐字节恢复写入槽。F 共同选位分支借用同前缀 FP32 的有序历史位置，并从本分支的原有 KV 取值。

直接验证逐条记录真实 logits top-1、草稿及接受长度。因果重建只复用同一目标在同一主前缀、同一候选前缀条件下的实际预测，到首拒即停。缺失的条件分支交给真实四位置验证，同时抽样将因果重建与四位置验证直接比较。报告每轮可提交数为接受草稿数加上一个目标 token。试验强制每轮沿归档续写前进一步，沿用忽略 EOS 的原诊断设置。

在 PRO 6000 项目根目录执行。

```bash
run="$PWD/run/pro6000_gdn_mtp_split_20261207"
prior="$PWD/run/pro6000_gdn_acceptance_20261207"
mkdir -p "$run/source"
cp -a deployment_variants/20261207/pro6000_* "$run/source/"
src="$run/source/pro6000_gdn_mtp_split"
bash "$src/launch_capture.sh" "$run" "$prior"
bash "$src/launch_branch.sh" "$run" "$prior"
```

汇总入口为 `aggregate.py`。四个 `{B,F}-{fp,lq}-scored.jsonl` 保存前缀、候选、目标与历史来源、原始或因果重建验收结果。 `F-*-branch/selection.json` 以去重字典保存有序远端位置与近期区间，并保留原生刷新时点。 BF16 隐藏向量原件保存于服务器运行目录。 `*-isolation.json` 包含本精度原生隐藏向量、目标预测、候选、真实写槽与 KV 恢复的核对记录。

## 四位置 FA2 核对

同一个 LeapQuant-B 目标用存档的候选串执行四位置验证，只切换目标注意力。保留验证形状、完整目标历史、prefill 调度和 W16 提交。下列命令沿用启动脚本的 PRO 6000 运行环境，使用空闲 GPU 和新的输出目录。

```bash
python -B -u "$src/backend_audit.py" run \
  --grouped "$run/B-lq-capture" --reference "$prior/natural-fp/reference.json" \
  --out "$run/B-lq-fa2"
CUDA_VISIBLE_DEVICES="" python -B "$src/backend_audit.py" compare \
  --fa2 "$run/B-lq-fa2" --grouped "$run/B-lq-capture" \
  --ordinary "$run/ordinary-lq/ordinary-top1.jsonl" \
  --reference "$prior/natural-fp/reference.json" --out "$run/B-lq-backend-audit.json"
```
