# GDN 与 KDA 的解码优化对照

所有开关均在原有的 SGLang batch=1 整模型 CUDA Graph 上运行。补丁基于已经用于正式评测的两个内核。原始权重文件、保护名单和正式输出目录可用于复核。

| 开关 | 适用配置 | 每步执行的工作 |
|---|---|---|
| `shared_qk` | GDN，K-Hadamard | 每个 K 头计算一次归一化与 Hadamard，将两条 FP32 向量写入临时工作区。共享该头的 V 分块从工作区读取。 |
| `shared_group` | GDN，K-Hadamard | 在同一个 CUDA 程序中处理相邻两个 V 分块，共用寄存器里的 Q/K。无需额外启动内核。 |
| `fwht` | KDA，V-Hadamard | 输入与读出各做七轮加减，再乘以归一化常数。 |
| `fwht_guarded` | KDA，V-Hadamard | 对七轮加减结果计算浮点误差界。若某个通道有可能跨过 BF16 舍入边界，该头的这一次旋转使用原实现。 |
| `fwht_sparse` | KDA，V-Hadamard | 只对舍入边界附近的通道重算原顺序点积，超过 32 个通道时整头回退。 |
| `packed` | 两模型，保护 16 行或列 | 顺序读写独立的 FP16 与 INT8 区。列布局仅映射小向量通道，行布局在寄存器中恢复原有求和顺序。固定评分名单与随机名单共用内核。 |
| `fold_input` | SR_G32_8、DAMP16（GDN 正式配置含 DAMP16） | 载入模型后一次性重排 V 投影和卷积权重，并按物理 V 顺序保存缩放因子。读出时恢复逻辑顺序，使用原门控、归一化与输出投影。 |
| `fold_full` | 同上 | 同时重排输出门投影、逐头归一化权重与输出投影的列。KDA 保留原 K 衰减门。权重排列在各自候选测试期间生效。 |

一次测试只启用一个开关。GDN 与 KDA 的选行依据、FP16 保护比例、INT8 尺度与舍入规则沿用该配置。分层检查覆盖读出、INT8 编码、FP16 保留值和 FP32 scale。简写 `H_G32_8` 与 `SR_G32_8` 按项目原定义为 G32 纯 INT8。`H_G32_16` 与 `DAMP16` 各保护 16 行。

## 复现

以下命令从 Ling 上的本项目根目录执行。测速时同一张 RTX 4090 独占计算负载。运行器使用服务器上原有的 Python、CUDA、SGLang 与校验过的两套 checkpoint。环境变量 `DECODE_AB_OUT` 指向独立的输出目录。同一次对照的各阶段使用同一路径。

```bash
cd /srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128
export DECODE_AB_OUT="$PWD/run/decode_ab_reproduction"
bash decode_ab/run_bench.sh kda preflight
bash decode_ab/run_bench.sh gdn preflight
bash decode_ab/run_bench.sh kda replay
bash decode_ab/run_bench.sh kda speed --rounds 4
bash decode_ab/run_bench.sh gdn replay
bash decode_ab/run_bench.sh gdn speed --rounds 4
python3 decode_ab/select_trials.py "$DECODE_AB_OUT" kda
python3 decode_ab/select_trials.py "$DECODE_AB_OUT" gdn
```

单个配置示例。将最后两条命令的开关与配置替换为要验证的组合即可重现对应实验。

```bash
bash decode_ab/run_bench.sh kda replay --pairs fwht/H8
DECODE_AB_EXTRA=0 bash decode_ab/run_bench.sh kda long --rounds 2 --pairs packed/H_G32_16
bash decode_ab/run_bench.sh kda answer --pairs fwht/H8
```

按实际名单复现整批长前缀和完整题时，可从本次的选择记录读出各模型的配置。两条长前缀路径都保留真实前缀的 KV。GDN 的正式题沿用原 81,920 上限及正式缓存大小。

```bash
observed="$PWD/run/decode_ab_20261201"
for m in kda gdn; do
    long_pairs=$(python3 -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["long"]))' "$observed/$m/selection.json")
    answer_pairs=$(python3 -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["answers"]))' "$observed/$m/selection.json")
    if [[ "$m" == gdn ]]; then
        read -r prefix pool < <(python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["prefix"],r["max_total_tokens"])' "$observed/long_followup/accepted.json")
        DECODE_AB_TIMING_PREFIX="$prefix" DECODE_AB_NATIVE_PREFILL_ONLY=1 bash decode_ab/run_bench.sh gdn long --rounds 2 --pool "$pool" --pairs "$long_pairs"
    else
        bash decode_ab/run_bench.sh kda long --rounds 2 --pairs "$long_pairs"
    fi
    bash decode_ab/run_bench.sh "$m" answer --pairs "$answer_pairs"
done
```

`speed` 同时生成单层 CUDA 事件计时。整模型 4,096-token 前缀预热 8 步、计时 64 步，49,152-token 前缀预热 8 步、计时 96 步。每一对使用同一段真实 token，按 AB、BA 交替。只计算解码段的墙钟吞吐。每组的速度增益取每对「候选 token/s ÷ 原版 token/s」的中位数。上机前，逐层固定输入取自 KDA 的真实留出文本，GDN 使用实际张量尺寸与固定随机输入。整模型再次跑两份独立留出文本、全部递推层、首步与后续真实 token。

`replay/<文档>/<配置>/` 保存每一步的状态哈希、原始 logits 哈希、采样结果、最大绝对差与相对 L2 差。`speed_4096/`、`speed_49152/` 保存原始配对秒数、token/s 与最后一步 logits 哈希。`answers/` 记录对应同题同 seed 的完整 token、终止原因、答案与原 CPU 评分器结果。完整题按同一配置已有的 seed 1 轨迹中最短的 EOS 题选择，选择时只读长度与终止原因。这个检查能发现输出轨迹改变，单题无法估算整套 AIME 的正确率差异。

若 49,152-token 单次预填充超出工作区，可先在 1,024-token 对照中核对分块预填充。本次 GDN 的分块控制最大相对 logits L2 差为 0.180，未通过验证。长前缀补测使用原生单次预填充，通过调整两版共同的 KV 预留量腾出工作区。实际输入长度、缓存量和原始异常记录位于 `long_followup/`，每组时间文件同时记录 `prefix` 与 `prefill_chunk_size`。`sr_first_layer.json` 的第 2 版给各条归一化路径传入独立的输入副本，以兼容 Ling 的原地归一化。

本次服务器上的 `python3 decode_ab/verify_results.py run/decode_ab_20261201` 逐项复核配对计时、每层每步状态、完整 token 哈希和对应历史作答，输出 `evidence_checks.json`。`summary.csv` 和 `summary.json` 由 `python3 decode_ab/report.py "$DECODE_AB_OUT"` 汇总。科研图可用安装了 Matplotlib 的 Python 执行 `python3 decode_ab/plot.py "$DECODE_AB_OUT"` 生成。

SR 投影排列的论文依据见 [DAMP v2 第 5.2 节](https://arxiv.org/html/2608.27513v2#S5.SS2)。
