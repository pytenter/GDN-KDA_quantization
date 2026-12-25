# SPEED-Bench 双卡独立留出实验

[中文报告](../../../results/gdn_speed_tau40_holdout_20261225_121308/REPORT.zh.md) · [结果与公开复算](../../../results/gdn_speed_tau40_holdout_20261225_121308/) · [正式队列](jobs.csv)

本目录保留实测时的源代码、队列和开发集固定深度选择记录。运行 `python3 -B selftest.py` 可在 CPU 上检查排程和审计逻辑。核验实测吞吐与区间请使用结果目录中的 `recompute.py` 和 `independent.py`。下方启动步骤记录原私有部署，依赖已授权的引擎、权重、历史曝光记录及封存输入。公开版本不包含上述私有材料。已完成批次继续使用原包校验清单，公开版文档更新后生成了独立校验清单。

## 实验设计

| 项目 | 事先确定的设置 |
|---|---|
| 负载 | NVIDIA SPEED-Bench 高熵 open_books，8K 和 32K 各 32 题。两个模型共用 64 题 |
| 双卡 | 以题分配 GPU 0/1。每卡每档 16 题，每题对两个模型使用同一卡号。两卡都依次运行 9B、4B |
| 请求 | 每个模型、题、方法测一次。每卡 512 条，合计 1,024 条，含 128 条普通解码参考。资格 6 个输入 × 8 组 × 2 卡 × 2 模型共 192 条，另行预热 |
| 八组 | AR、开发集 Best Fixed、Draft & Verify、SpecDec++、SVIP、S-fast、Utility-V3、TAU40 |
| 引擎 | 单卡 TP1、batch 1、贪心、seed 1、非思考、自然 EOS、最多 4,096 个输出，原项目 SGLang 0.5.19 |
| 状态与执行 | GDN FP32、ReplaySSM 32 槽、完整 BF16 KV、原生 MTP 单链、两条路径各 32 路 Split-KV，CUDA Graph 开启 |
| 主比较 | 每个模型每档的 TAU40 对开发集选定 Fixed 的真实解码吞吐。配对重采样 50,000 次，四个区间分别按 98.75% 计算 |
| 用时 | 两卡并行，从启动到完成标记为 3 小时 37 分 56 秒。包含独立复算共 3 小时 39 分 38 秒 |

### 留出集边界

历史项目在 8K 低熵档已经用完新题，32K 当时仅剩 10 题。本轮选择两档一致的高熵子集。结论仅覆盖这里的 open_books 负载。不要与之前混合高低熵的开发主表拼接或直接比较绝对 tok/s。

原库存由 20261216 的多参考实验建立。`data/partition.json` 和 `data/future.json` 只用于核对原题池出处与身份，后者的旧候选和统计计划不适用于本轮。原始 8K / 32K 高熵池已做过源 ID、题号、文本、输入及近重复检查，开发样本取走后分别有 395 / 413 条元数据。脚本校验全部 808 条原始元数据文件的 SHA-256。若没有原文件，可按历史四分位和 446 排序从原 CSV 恢复，摘要必须相同。

`data/history.txt` 是 256 个早期评估样本的题号、文本摘要和输入摘要与 128 个训练 ID 的并集。脚本还检查 r2 两模型的私有输入、预热及 `SPEED_ROOT` 中常见运行目录的选择表、已选样本和部署元数据。自动发现范围见 `holdout.py` 的 `extra` 函数，不能覆盖服务器任意位置的其他实验。运行前核对历史清单，若另有曝光需把额外题号、源 ID、文本或输入摘要放入 `EXTRA_EXPOSURE`。归档可见范围以外的语义近似与预训练重叠无法排除。

只用合格性、输入长度、摘要与确定性排序选题。按分档内有效输入长度重分四分位，每层用固定盐值 446 和题号的 SHA-256 排序取 8 题，交错分给两卡各 4 题。分词器只处理入选 64 题，逐条核对原始文本摘要、输入长度和小端 uint32 token 摘要。备选的预分词路径直接比对原归档输入摘要。脚本将选择表及输入封存到新输出目录，在 `SPEED_ROOT` 写入单独的 `.speed-holdout-446-v1.json` 登记。恢复时校验原锁定清单，不再抽样。训练、选深、调阈值和资格检查都不用这 64 题。

### 固定深度与方法

`data/fixed_dev.csv` 来自 `results/gdn_4b_512_20261223_1354/data/{9B,4B}/requests.csv`。旧开发集每档 16 题，8 道高熵、8 道低熵。对每个模型和长度在原生 Fixed-1 到 Fixed-15 中按总解码 token 数除以总解码时间取最大值。脚本会在读取留出池前复核四个选择。

| 模型 | 8K | 32K |
|---|---|---|
| Qwen3.5-9B | Fixed-5 | Fixed-4 |
| Qwen3.5-4B | Fixed-5 | Fixed-5 |

`runtime/GDN_TAU40_CrossTask/prepare.py` 统一定义运行映射。普通解码用 `ar`，固定深度走 `fixedK` 原生路径。Draft & Verify 对应 `dv`，SpecDec++ 对应 `specpp`，均沿用项目适配。SVIP 用 `svip-tuned`，S-fast 用 `svip-h16` 和 `svip-h24`，阈值 1.6 / 2.4。内部对照 Utility-V3 用 `v3`。TAU40 保留 `linearTau11` 的 F1b 和统一一步前瞻停止，τ 固定 0.40。可选草稿上限为 15。各组实现以冻结项目代码为准。

`jobs.csv` 为完整正式队列，`unit` 是留出位置代号。每个模型同卡 AR 集中运行，所有对应投机请求逐 token 比对。七个投机臂在题内连跑，顺序采用配对反向排列，确保每个卡、模型、档位与长度层内各臂的平均位置都是第 4 位。单遍计时和 AR 分块次序不能消除所有热漂移。报告同时提供同卡明细。

## 安装与启动

原服务器需要 Bash、GNU coreutils、NVIDIA 工具、Python 3.10+、NumPy 1.22+、原版项目 PyTorch / SGLang / Transformers 环境、tokenizers、Jinja2 以及用于读取原输入的 PyArrow。建议用 tmux。使用支持硬链接和文件锁的私有本地盘，留足缓存、日志和逐轮数据空间，建议至少 10 GiB 可用。不要把新批次放到原部署、解压目录或公开仓库中。

| 变量 | 含义 |
|---|---|
| `PREVIOUS` | 真实私有 `gdn_p1_p2_20261223_1846_r2`，含 `manifest.private.json`、`deploy/P2`、两卡缓存、权重校验清单和 `plans/formal0.json` |
| `AB4_PY` | 与原 `base.sh` 中 PY 相同的 Python 可执行文件 |
| `CT_ORIGIN` | 原 `base.sh` 的目录。若未设，`start.sh` 从 `$PREVIOUS/ops/origin` 读取 |
| `SPEED_ROOT` | 历史私有 run 父目录，默认取 `PREVIOUS` 的父目录。需可写入单独的封存登记 |
| `RUN` | 全新私有输出目录的绝对路径，首次运行前不要创建。路径用解析后的真实路径，末尾无斜杠 |
| `PAPER9`、`PAPER4` | 可选，分类头的部署目录，含 `src/paper.py` 和 `selected.pt`。默认来自原 base.sh 的 O、W。模型根目录由原 V、M 指定 |
| `HOLDOUT` | 默认 `$SPEED_ROOT/gdn_mtp_v3_multiref_20261216_2140/private/untouched.json` |
| `INVENTORY` | 缺少默认封存清单时由 `$SPEED_ROOT/gdn_mtp_v3_gpu_pilot_20261216/inventory.csv` 恢复并核对原摘要 |
| `SPEED8_PARQUET` | 默认 `$SPEED_ROOT/gdn_replay_motivation_20261211/inputs/throughput_8k.parquet` |
| `SPEED32_PARQUET` | 默认 `$SPEED_ROOT/gdn_draft_budget_ablation_20261206/inputs/throughput_32k.parquet` |
| `TOKENIZER_DIR` | 默认 `$SPEED_ROOT/gdn_query_state_reader_20261213T0556Z/model-meta`，含原分词器和聊天模板 |
| `SPEED_DEPS` | 可选，历史 PyArrow 等依赖目录，默认在 `gdn_mtp_v3_component_ablation_20261216/deps` |
| `SPEED_TOKENS` | 可选，验证过的私有 JSON，以 question_id 或 input_sha256 索引原 token 数组或含 input_ids 的对象。指定后替代 Parquet 路径 |
| `EXTRA_EXPOSURE` | 可选，补充历史曝光文件，UTF-8，每行一个标识或摘要，无表头 |

把路径替换为服务器实际值。`start.sh` 会自动封存再启动两个 worker，与手工运行 `bash run_all.sh --prepare-only` 后接 `bash launch.sh --resume` 等效。两种用法选一种即可。`--prepare-only` 会锁定抽样，切勿当成可反复换题的演练。仅需要无 GPU 演练时直接执行 `python -B selftest.py`。

```bash
umask 077
export PREVIOUS="/原私有盘/run/gdn_p1_p2_20261223_1846_r2"
export AB4_PY="/原推理环境/bin/python"
export SPEED_ROOT="/原私有盘/run"
export RUN="/私有输出盘/gdn_speed_tau40_holdout_$(date +%Y%m%d_%H%M%S)"
bash start.sh
```

`start.sh` 新批次先做本地检查和选题封存。若装有 tmux，启动后查看 `$RUN.driver.log` 及 `$RUN/ops`。无 tmux 时可事先在持久会话运行 `bash run_all.sh`，手动设好 `CT_ORIGIN`。进度文件约每 90 秒更新一次。出现中断先核实运行状态。仅当原任务已经停止时，从同一个 `RUN` 恢复，用 `bash start.sh --resume`。无 tmux 时用 `bash run_all.sh --resume`。已完成的请求和计划哈希逐一核验，完成批次仅重新核验结果。不得删除登记、收据、原任务或运行目录。

```bash
"$AB4_PY" -B status.py "$RUN"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$AB4_PY" -B score.py "$RUN"
```

## 结果与复算

成功标记是 `DONE.json`。原始性能记录、协议、题目与环境留在私有目录。只带回 `SPEED_TAU40_Results.zip` 内的白名单文件。`REPORT.md` 含 9B、4B 两张主表与四个主比较。`rates.csv` 同时提供直接汇总倍率和同卡倍率，`effects.csv` 给出 TAU40 对所有其他方法的分档、按模型合并和总体比较，`cards.csv` 为分卡结果，`mechanism.csv` 为轮次统计。`requests.csv`、`rounds.csv.gz`、`packets.csv.gz` 提供脱敏复算数据。解压结果包后进入同名目录执行以下命令。

```bash
sha256sum --quiet -c CHECKSUMS.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B recompute.py
```

解码 tok/s 是首包后的 token 总数除以从首包到请求结束的总秒数。端到端按全部输出和请求总时长计算。倍率先在相同卡和相同题组内计算总吞吐之比，再取两卡等权几何平均。它与两卡合并 tok/s 直接相除可能略有差异。重采样以题为独立单位，按卡号与档内长度四分位分层。每次抽样两个模型和所有方法共用同一组题重数。四个主要比较用 Bonferroni 校正，其余 95% 区间仅作描述。禁止对结果不利、提前结束或触及上限的题做事后剔除。

## 代码与记录来源

- [项目快照 d119e50](https://github.com/pytenter/GDN-KDA_quantization/tree/d119e508256798cd6f01c05acb8aa733e58b8501)
- [历史库存检查](https://github.com/pytenter/GDN-KDA_quantization/blob/d119e508256798cd6f01c05acb8aa733e58b8501/results/gdn_mtp_v3_component_ablation_20261216/independent_inventory.json)
- [原封存池](https://github.com/pytenter/GDN-KDA_quantization/blob/d119e508256798cd6f01c05acb8aa733e58b8501/results/gdn_mtp_v3_multiref_20261216_2140/future.json)
- [固定深度开发扫描](https://github.com/pytenter/GDN-KDA_quantization/tree/d119e508256798cd6f01c05acb8aa733e58b8501/results/gdn_4b_512_20261223_1354/data)
- [原八组适配代码](https://github.com/pytenter/GDN-KDA_quantization/tree/d119e508256798cd6f01c05acb8aa733e58b8501/deployment_variants/20261223/gdn_tau40_cross_task_20261223_2145)
