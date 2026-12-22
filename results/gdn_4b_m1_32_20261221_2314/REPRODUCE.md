# Qwen3.5-4B 扩大复核的复算与复跑

本目录以 **GDN-KDA_quantization 的 c054a6aa2bf93bad0f74a31b31efab914cac7f9c** 为基准。原 [4B 迁移实现](https://github.com/pytenter/GDN-KDA_quantization/tree/c054a6aa2bf93bad0f74a31b31efab914cac7f9c/deployment_variants/20261221/gdn_4b_transfer_20261221_2040) 中 M2 是上一轮预设比较。本轮预先指定原价 M1，未重新运行 M2、9B 或 KDA。上轮结果未并入 4B 面板。

## 本地 CPU 复算

服务器使用 Python 3.11.16 和 NumPy 2.3.5，本地复算还验证了 Python 3.12 和 NumPy 1.26.4。在本结果目录执行，保留仓库中对应的部署目录。若需保留原文件，可在单独的 Git 工作树复算。重写的压缩文件可能有不同的压缩头日期，数值比对应使用独立校验器。

```bash
shasum -a 256 -c CHECKSUMS.sha256
(cd plan && python3 -B check_plan.py)
python3 -B scripts/windows.py 4B 9B
python3 -B scripts/analyse.py 4B 9B
python3 -B scripts/independent.py 4B 9B
python3 -B scripts/tail_checks.py
python3 -B scripts/findings.py
python3 -B scripts/report.py
```

已附历史 9B 的受限子集。要从原基准提交重建该子集，先在上一段的 windows.py 命令之前执行以下命令。REPO 指向该提交的检出目录。

```bash
python3 -B scripts/extract9.py "$REPO"
```

- `plan/` 保存冻结题单、双卡队列和校验器。两张卡按原始队列分别运行 112 条请求。
- `data/4B/requests.csv` 按原卡号和顺序记录请求、输入输出摘要、首包与窗口时钟。时间单位秒。n512、t512 等是跨界包累计输出数和相对提交时间。短于对应窗口的值为空。输出上限包含首包，首包计入端到端吞吐。
- `data/4B/packets.csv.gz` 保存非空增量包的累计交付量及相对时间。`rounds.csv.gz` 的 round 从 1 开始，k 为实际草稿数，L 为引擎报告的首拒前接受数，N 为实际交付增量。verify_width 为 k+1。decisions 和 extra_reads 之和为控制读回次数。wall_ns 是相邻调度器交付结束间隔。forward_wall_ns 是主机侧前向区间，不能充当单独的 GPU 内核时间。sync_ns 只用于描述阻塞，不另加进整轮时间。A1 没有投机轮。
- `data/4B/qualification*.csv` 和 `gate32.json` 为 96 枚短测，单独记录宽度、首拒、回绕、合并、验证与裁剪。另有短输入预热、长输入预热与 28 组分片对照。`equivalence.csv` 是私有侧整条输出直接比较，CPU 端再核对摘要。`environment.json` 给出引擎、源码、图形状、物理状态、权重与真实命令参数。UUID 和私有路径以逻辑设备号、同机校验结果和变量替代。`attempts.csv` 记录启动时间与退出码，区分预检和正式阶段。
- `tables/4B/` 与 `tables/9B/` 含 windows、clock、selection、assignment、native、paired、rates、comparisons 和 independent。分别为逐题窗口、时钟核验、折外选深、计分题分配、固定深度明细、逐题配对、计数与速率、相对收益与区间、独立核验结果。First 是清单指定的 first_fixed_k，CV4 是本组四档折外选择，CV15 仅用于 9B。速率表的绝对 tok/s 按总 token/总秒。相对收益按卡和长度分单元求比再等权合并，不能直接除两列汇总速率。百分数列以 pct 或 lo95、hi95 标记，ratio 为倍数。
- `tables/4B/common_clock/` 是补充敏感性复算。已自然结束或到达全局上限时按完整请求，否则使用穿越边界的整轮调度器时钟，和 9B 可取的历史口径相同。9B 部分 A1 短窗口没有时钟，因此不报告 9B 短窗相对 A1 的比较。
- `tables/draws.csv.gz` 保存每次抽样的题目权重，首列 keep 表示该次抽样是否有效。公开版以压缩 CSV 保存原 NumPy 数组，按 draws.json 中的 SHA-256 校验原始权重。独立复算器从原始脱敏记录重新计算每个截取点、交付数及计时，按“全组减去计分折”求训练时间，利用同题同长度时最小总时间等价于最大总吞吐交叉核验全部选 k 决策。按配对时间比另算增益，使用排序后线性插值核对区间。

## 授权服务器复跑

GPU 复跑依赖前一轮 4B 的私有部署、权重与源码、P1 formal、P0 aligned2 运行时和已绑定的两张卡。原始输入、输出、草稿、系统日志和设备身份保留在授权环境。以下命令从仓库根目录执行。

```bash
export A=/absolute/path/to/gdn_4b_transfer_20261221_2040
export O=/absolute/path/to/gdn_mtp_p1_20261218_1557/formal
export V=/absolute/path/to/gdn_mtp_utility_v3_20261215
export M=/absolute/path/to/Qwen3.5-4B
export PY=/absolute/path/to/sglang-environment/bin/python
export W=/absolute/path/to/a_new_private_run
bash deployment_variants/20261221/gdn_4b_m1_32_20261221_2314/replay.sh new
tmux list-sessions
tail -n 1 "$W/ops/progress.jsonl"
tail -n 4 "$W/ops/all.log"
```

[replay.sh](../../deployment_variants/20261221/gdn_4b_m1_32_20261221_2314/replay.sh) 串联授权环境下的复跑步骤。它会复制上一轮代码、校验冻结摘要，再用 `adapt.py` 修改隔离副本并核对 `src/online3.py`。可在 `online3.patch` 审查差异。输入取自 P1 已曝光开发题，预热与资格检查另用上一轮两题。新队列由 `prep32.py`、`launch32.py`、`jobs4.py`、`auto32.py` 代替旧的 16 题、短预算初筛和重定价包装。沿用单卡进程锁、UUID 校验、独立端口和图缓存。短测使用 `p1check`，正式使用 `ar` 与 `m1formal`，后者关闭额外分项计时。

中断后先检查 tmux 会话、GPU 占用、`ops/`、`out/` 和 `COMPLETE.json`。仍有进程时只查进度。确认进程退出后，在相同环境中执行 `bash deployment_variants/20261221/gdn_4b_m1_32_20261221_2314/replay.sh resume`。已有完整收据按协议和哈希复用，遇到 A1 分叉需先隔离和审计。私有目录中 `"$PY" -B export32.py` 从完整收据导出脱敏结果，`"$PY" -B ringcheck.py` 独立重放资格检查的状态指针。整理新结果时，将脱敏导出物、questions.json 和 qualification_rounds.csv 放在独立的 data/4B 目录中。binding32.json 使用 adapt.py 输出的缩进和字段顺序，以匹配运行清单中的原始文件摘要。公开副本已确认该文件与导出版本逐字段相同，且文件哈希与全部 8 个引擎阶段一致。保留原始运行树在授权环境。
