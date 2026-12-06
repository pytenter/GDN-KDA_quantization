# 2026-12-05 实验源码与复现入口

仓库底本为 [56b7e8ca](https://github.com/pytenter/GDN-KDA_quantization/tree/56b7e8ca27dfa093eb0182ecb505a7d1d3793b04)。[源码清单](source_inventory.jsonl) 给出原件 SHA-256、候选版 SHA-256 和关系。SGLang 0.5.19 的双 4090 实机 worktree 指向 `0bcd822377da7b5718e674eaf9c870d349424dd1`。租卡实存运行版本为 0.5.19，租卡部署树缺 Git 元数据。LeapQuant [参考实现](https://github.com/leapquant/LeapQuant/tree/cd137e74928ce7284aef087233a390360d3ff073) 是 `cd137e74928ce7284aef087233a390360d3ff073`。Ada 实验重新实现了实际 rank-4 载荷和稠密窗口的写回，使用 Triton 和各自的更新链。

| 实验 | 入口和有效源码 | 已发布的通用依赖 |
|---|---|---|
| KDA 256K FP 同协议复跑 | [kda_fp_256k](kda_fp_256k/) | `study.py`、真实 CPU FrozenV4 评分 |
| KDA 256K LeapQuant A | [kda_leapquant_w16](kda_leapquant_w16/) | `kda_fast_state.py`、Stage 0 窗口、租卡兼容协议 |
| KDA 原生 R128 W16 256K | [kda_native_w16](kda_native_w16/) | [stage0_w16](stage0_w16/) 和仓库 Ling 路由 |
| KDA LeapQuant NEXTN/RIFT B/C/D | [kda_nextn_rift](kda_nextn_rift/) | Stage 0 基础、真实 MTP 权重、256K 协议 |
| GDN 原生 W16、B/C/D | [stage0_w16](stage0_w16/) · [gdn_nextn_rift](gdn_nextn_rift/) | 仓库的状态、图模式和站点部署基础 |
| GDN 混合精度 K 行保护 LS 补跑 | [gdn_row_ls](gdn_row_ls/) | 原混合精度 runner 与对应的校准名单 |
| KDA W16 直接读出三路配对 | [kda_w16_readout](kda_w16_readout/) | [固定轨迹与源码哈希](../../results/kda_w16_readout/protocol.json) |
| KDA SPEED-Bench 32K 直接读出与 KV-only | [kda_direct_speedbench](kda_direct_speedbench/) · [kda_kvonly_prefill](kda_kvonly_prefill/) | [同卡配对协议与结果](../../results/kda_kvonly_prefill/) |
| KDA SPEED-Bench 32K 草稿 KV 预算消融 | [kda_draft_budget_ablation](kda_draft_budget_ablation/) | [九组同卡配对、刷新诊断与结果](../../results/kda_draft_budget_ablation/) |
| KDA SPEED-Bench 32K 草稿 KV 1,024 补测 | [kda_draft_budget_1024](kda_draft_budget_1024/) | [四档预算实验表与同卡配对](../../results/kda_draft_budget_1024/) |
| 双 4090 定长计时 | [dual_4090_long_decode](dual_4090_long_decode/) | 普通和投机同一 SGLang 入口、冻结协议、两个 checkpoint |
| GDN LeapQuant A/B/D | [运行与发布入口](gdn_leapquant_abd/README.md) · [180 条正式评分](../../results/gdn_leapquant_abd/) | 双卡计时代码的共享后端 |
| RULER 128K | [ling_ruler_128k](ling_ruler_128k/) | KDA B/C/D 运行资产、NVIDIA 固定生成器与评分器 |
| 冻结 CPU 评分 | [AIME26 FrozenV4](scoring/aime26_scorer_v4.py) | 仓库 `score.py` 和各配置的评分入口 |

部署模板使用仓库已有的 [站点示例](../../config/site.example.json) 和 [渲染工具](../../tools/render_site.py)。模板保留原模型框架、资格检查与算法逻辑。设备选择用站点变量，例如 `GDN_KDA_GPU_RENTAL_A`、`GDN_KDA_GPU_LING_0` 和 `GDN_KDA_GPU_AUX_2`。变量的值是 `nvidia-smi` 报告的完整 GPU UUID。目录中的校验清单面向出版副本。渲染到独立目录后，按站点实际字节生成执行清单，并在该站点重新做资格检查。历史收据绑定原始部署字节。

## 运行条件

以已有通过资格检查的 SGLang Linux 环境为基础，安装 PyTorch 2.9.1+cu128 和匹配的 Triton/CUDA 12.8。按原部署布局提供模型、tokenizer、工作树和协议。精简 [公开协议索引](../../results/protocols/aime26_inputs.json) 可以核对题号、长度和哈希。实际推理使用绑定到这些哈希的完整 token 协议，CPU FrozenV4 还需要独立的 gold。发布目录提供评分器本身，评分器与 gold 的 SHA 见 [证据索引](../../results/protocols/evidence.json)。部署所需资产和规格，包括 `ops/models-ready.json`、图形运行参数和校准名单，仍在原站点。

KDA 租卡实际 `source/gpu2/endpoint_protocol.py` 存于 [kda_runtime](kda_runtime/endpoint_protocol.py)。该文件与 GitHub 根脚本属于不同版本。共享的正常 kernel、评分入口和路由请从底本取用，检查源码清单中标注的变体。

## AIME26

以下是对应的启动命令。每条都从独立的已配置站点执行，输出目录与已有实验隔离。变量及资产位置以各启动脚本中的读取路径为准。

```bash
bash /path/to/site/kda_fp_256k/run.sh a
bash /path/to/site/kda_leapquant_w16/run.sh a
python3 /path/to/site/kda_native_w16/launch.py gpu2
python3 /path/to/site/stage0_w16/launch.py a fixture
python3 /path/to/site/stage0_w16/launch.py a formal
```

KDA FP 接续同槽已冻结的 LeapQuant 协议和计划。三张租卡的槽位分别为 `a`、`b`、`c`。B/C/D 的站点副本需要本地 `native_256k_protocol.json`，SHA 为 `71100b47ef5035ab7db48e3c29dd2e01d45472340e060182803291314b54d38f`。完成站点替换后，执行目录的 `SHA256SUMS` 应包含完整协议和实际部署字节。三个配置使用相同目标和同一份已提取的 Ling-base 第 24 层草稿。

```bash
cd /path/to/site/kda_nextn_rift
# 使用部署版源码与完整协议生成 SHA256SUMS 后运行。
bash run.sh B
bash run.sh C
bash run.sh D
```

GDN C128 B/C/D 的 `owner.py` 通过 `DYN_MODEL` 和 `DYN_SLOT` 选择原调度。GDN 的槽位 a、b、c 分别运行 D、B、C。它读取部署好的 Stage 0 和 `release.json`，并复查自己的 `source-lock.json`。

```bash
DYN_MODEL=gdn DYN_SLOT=a python3 -B /path/to/site/gdn_nextn_rift/owner.py
```

K 行 LS 补跑沿用发布底本的 `gdn_fast_state.py`，SHA 为 `da17f6a88228c555d1d77e74e974724f3bcc03fd0fa54ea523a19ee5af2c5a56`。在独立补跑目录生成 `ls_codec.py`，然后提供原量化失败证据和冻结名单。

```bash
patch -s -o ls_codec.py /path/to/site/gdn_fast_state.py codec.patch
python3 -B node.py a
```

## 双卡 10K / 40K / 80K

将 [计时 overlay](dual_4090_long_decode/) 部署到站点项目的 `run/<timing-cohort>/`。该目录添加完整 `kda_protocol.json`，项目的 `run/gdn/endpoint_protocol.json` 同样使用冻结原件。Ling 的 `ling-draft/model-mtp.safetensors` 保存于计时目录。选择一个空的新输出标签。原始内核准备、回放检查和每个窗口的流式计时保留在 overlay 中。

```bash
bash run/<timing-cohort>/launch.sh gdn full 81920 gdn-full-new
bash run/<timing-cohort>/launch.sh kda rift 81920 kda-rift-new
```

将模型参数改为 `gdn` 或 `kda`，配置参数改为 `fp`、`leap`、`full` 或 `rift`。同模型四组用同一设备。固定长度计时使用 `ignore_eos=True`，公开结果保留首次 EOS 的位置。查看已完成结果无需 CUDA。

```bash
python3 tools/summarize_results.py --output /tmp/gdn-kda-summary.json
cmp /tmp/gdn-kda-summary.json results/summary.json
```

GDN LeapQuant A/B/D 在部署副本中使用原布局 `run/<gdn-abd-cohort>/source/`，相邻目录放同一计时后端。应在 `plan.json` 中设置两张卡的 UUID，并为站点保存 `SOURCE_SHA256SUMS` 与 `BACKEND_SHA256SUMS`。两张卡的启动入口分别为 `bash source/run.sh 0` 与 `bash source/run.sh 1`，真实 owner 闭合后用 `bash source/finalize.sh` 做独立汇总。原记录中的运行仍保存在原站点。

## RULER

使用 [NVIDIA RULER v1](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a) 的 `niah_multivalue`。在其官方布局中准备语料、固定 tokenizer 与答案前缀。使用现有 KDA B/C/D 归档与草稿 checkpoint，配置独立输出目录。复现使用实际 GPU 诊断与正式 A/B 计时配置。

```bash
python3 prepare.py /path/to/RULER /path/to/Ling-3.0-tiny data
bash run.sh audit C
bash run.sh formal C
```

另一张设备使用 D 分片，审计和正式输出分别保存。公开端点的可复算数值见 [RULER 结果](../../results/ruler_128k/README.md)。生成语料、答案、逐 token 跟踪和原站点运行配置留在实验存储。
