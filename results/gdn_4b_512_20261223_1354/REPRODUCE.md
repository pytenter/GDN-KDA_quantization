# 4B 增补实验复算说明

## 复算脱敏数据

Python 3.12、NumPy 1.26.4。下列命令在本目录运行。保持仓库目录结构，复算器会核对同一检出中的部署代码。历史文件取自基准提交 `b660e474bee9fb9979ae50f25601a589472af04d`。原 224 条和历史 9B 子集都已附带。重建 CSV 会改变压缩头时间，请在副本中执行。

```bash
REPO="$(cd ../.. && pwd)"
shasum -a 256 -c CHECKSUMS.sha256
python3 -B plan/check_512.py --repo "$REPO" --new data/4B/requests_new.csv
# 如需从历史 P1 文件重新提取 9B，取消下一行的注释
# python3 -B scripts/extract9.py "$REPO"
bash scripts/recompute.sh
# 可选，重新绘制曲线和刷新离线网页。绘图依赖 matplotlib
python3 -B scripts/curves.py
python3 -B scripts/reader.py
(cd tables/paper && pdflatex -interaction=nonstopmode -halt-on-error tables.tex)
```

- `data/history/` 是上轮 224 条。新增正式请求、资格、漂移分别见 `data/4B/requests_new.csv`、`qualification.csv` 和 `requests_controls.csv`。正式合并表 `data/4B/requests.csv` 按历史队列接新增队列排列，原始任务 ID 和阶段见两份计划表。漂移与正式记录始终分开。
- `packets.csv.gz` 记录首包起的累计交付和距提交秒数。短窗只计上限内 token，计时取达到或跨过上限的首个包。自然提前结束或 4,096 窗口用完整请求。每个窗口的纯解码同时扣除第一个非空包的 token 和 TTFT。首包包含一枚。
- `rounds.csv.gz` 的 k、L、N 依次为本轮草稿数、引擎接受数和实际交付增量。N 计入目标补发，末轮按上限或 EOS 裁剪。verify_width 为 k+1，draft_graph_steps 为 k−1。decisions 加 extra_reads 为控制读回量。sync_ns 为读回等待，它在墙钟内。按总解码秒除以有效轮数计算主表轮时。另保留相邻提交的调度器时钟 wall_ns 和主机 forward_wall_ns。三者不能相加。正式计时不启用额外 CUDA Event 探针。自然输出前后可能有重叠调度，未交付尾轮不计入交付轮数，实际造成的等待随请求墙钟计入。
- `tables/4B/` 和 `tables/9B/` 中 `windows.csv` 是每个实际窗口，`selection.csv` 含各折训练速率和每个 k 的 Bootstrap 选中次数，`assignment.csv` 记录折外分配，`native.csv` 为固定曲线，`rates.csv` 含选深完整分布和控制成本，`paired.csv` 为题级配对，`comparisons.csv` 给出收益与区间。主报告使用加入漂移标志的 `tables/effects.csv`。M2 / M1 单独见 `tables/pricing.csv`。百分数按 100 为单位。正值表示分子更快。
- `draws.csv.gz` 及其 JSON 来自上轮。每一次有效重采样都使用同一组题权重覆盖全部方法，重新进行四折固定深度选择。原 4 档按低熵 8K、低熵 32K、高熵 8K、高熵 32K 顺序分别是 4～7、3～6、2～5、1～4。CV15 允许 1～15。First 仅为清单预置的单个起始深度，未用于选择主方法。普通 AR 与 M1 对齐输出。主表将两档四个设备长度单元内的总吞吐比等权几何平均。
- `scripts/independent.py` 从原始逐轮记录、分包时钟和题单独立构造窗口，按总时间减去计分折的时间复算选深。利用同题同 token 数的等价关系，以配对时间比复核加速、区间与轮时分解。9B 全 128 题仅作历史描述，单列 `tables/9B/full128.csv`。两模型主对比只使用匹配的 32 题。既有 9B 在短窗口缺少部分 AR 分包时钟。短窗同口径敏感性分析以调度器累计时间截断投机方法。
- 六张论文表的全部数字保留三位小数。CSV 原始与中间统计保留复算精度。若有 † 标志，请同时查阅 `data/4B/DRIFT.md` 及 `tables/drift.json`，不要用跨批差异声称确定优势。

## 数据边界和告警

- 正式批次通过检查后才合并。原始发布时的进度采样到最后一条 post 完成前为止，最终监控见 `data/4B/final_status.json`，正式与控制实数以 `COMPLETE.json`、`attempts.csv` 和 `tables/coverage.csv` 交叉确认。进度采样中的平均速率混合方法，不能用作主表吞吐。
- `tables/sensitive.csv` 列出所有触发规则的比较。若需消除跨批偏移，`tables/retest.csv` 列出相应的同题同卡方法组合，按最长请求复用短窗口，对涉及重新选深的分层保留全部十五档。此清单未执行，不计入本次工作量。4,096 主窗口下，8K 及其中部分子组的 M1 与 M2 差距在警报范围内。
- `tables/controller.csv` 的 host_apply 是选择本轮图宽的主机调用计时，并不覆盖全部控制开销。仅新增记录有这一列。读取等待可能包含先前的 GPU 工作，不能用它替代控制算法增量，也不能再加到总墙钟上。总时间包含实际控制路径。
- 当前副本保留全部脱敏收据。未包含原始提示、生成内容、逐 token ID、模型参数和私有服务器标识。SHA-256 只用于核对完整性，完整 token 一致性由授权机的独立核对提供。原始任务包在 `plan`，交付目录采用本机相对链接。

## GPU 复跑

只在已授权私有服务器使用。LAST 指向上次 4B 224 条的私有部署，X 指向历史 gdn_mtp_component_selection_20261217_2025，W 为独立新目录。依赖 LAST 的私有 base.sh 中的运行时、4B 权重和原始迁移目录。不得将当前已完成的 W 用作新实验目的地。用户未要求扩大实验，以下命令仅用于可复现性。

```bash
DEPLOY="../../deployment_variants/20261223/gdn_4b_512_20261223_1354"
export LAST=/absolute/path/to/gdn_4b_m1_32_20261221_2314
export X=/absolute/path/to/gdn_mtp_component_selection_20261217_2025
export W=/absolute/path/to/fresh_4b_supplement
bash "$DEPLOY/replay.sh" new
tmux list-sessions
tail -1 "$W/ops/status.jsonl"
tail -5 "$W/ops/driver.log"
# 仅确认任务已退出，且已审计失败原因后
bash "$DEPLOY/replay.sh" resume
```

`setup_collect.py` 按 P1 原 128 题及 0 折留出规则，复用真实 carry 采集和首拒掩码，生成专属训练副本。P1 的 4,096 维头改为 2,560 维。保留用于选择分类头的原训练侧费用和实测读回，D&V 的 α 固定 0.9。重新拟合可能因实测费用波动改变选择，复核实际运行请使用授权机的冻结分类头与配置。禁止以 9B 分类头替代。特征和导出参数只留在私有目录。无需为普通方法复制完整隐藏状态，SpecDec++ 直接使用分段图已更新的 carry。资格阶段才额外保存 carry 做 CPU 对照。

`bind512.py` 重新核对原配置与价格摘要、输入和物理 GPU，恢复 M2 并绑定 4B 分类头。`adapt512.py` 生成新队列依赖和状态回放检查。调度、校验和脱敏导出分别见 `audit512.py`、`ring512.py`、`export512.py`。原启动器 `launch512.py` 作为冻结版本留存，正式监督器调用增加序列化核对与尾部诊断的 `audit512.py`。新旧两个校验器不改变引擎或已冻结方法。每张卡独立锁、缓存与设备校验。训练、资格、pre、正式、post 串行分阶段，每卡的原始请求按题单和方法唯一键，先核对原始收据再续跑。任一原始输出分叉都需独立审计。复跑不需要推送、额外模型或未曝光题。
