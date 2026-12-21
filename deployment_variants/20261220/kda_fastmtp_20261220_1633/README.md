# Ling-3.0-tiny 单层 MTP 的四步自蒸馏

本目录在原 kda_draft_quality_20261220_1429 的隔离副本中工作。固定 P2.7 依据为 5568401d3f48999aed9abccf35287e763782b391。原生验证、提交和分片内核沿用上轮，移除了与这轮无关的五层特征采集。未对全局 SGLang、目标模型或 C5-11 做修改。这里的 FastMTP 式仅指递归训练。

## 输入与版本

- 参考包 `Ling_KDA_FastMTP.zip` 的 SHA256 为 `db27b9d9d0648fe7c88ccebf3756a77271cb549f135ed32e49ecbcf164b1dfe4`。目录 `Ling_KDA_FastMTP/` 只发布代码，SHA256SUMS 对应公开版。
- 在同一授权主机上的新私有工作目录复现。保留原 `SOURCE_RUN` 环境，`private/inputs.json` 和只读 A1 证据来自已核验的 kda_draft_quality_20261220_1429。与该目录同级的旧部署提供 SGLang 0.5.19、已核验的目标模型和 403 项 tiny-base 头。这里没有附带私有模型及文本。
- 获取 [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b/data) 的 Apache-2.0 训练划分文件 train-00000-of-00001-b42a775f407cee45.parquet，仅存私有主机 `private/source/train.parquet`。核对 SHA256。只读首条用户提示，不使用该数据集的回答。按树、正规化提示、模板 token、字符 5-gram 重叠去重。与 32 条已曝光输入另查字符 12-gram 及摘要，未访问封存题，没有保证排除所有语义近似。随机种子 446，备用顺序预先生成，训练少于 5 枚或开发少于 16 枚回答时在同一划分补足。较长组按字符长度选取。
- `reference.py` 仅为本地 HF 版本兼容，补足 FX 检测及默认 RoPE 接口，恢复已核验配置中的空 scaling。跨盘分片通过 `verified.py` 严格核对路径及文件摘要后读取。未放宽官方层数值阈值。真实采集使用 A1 的最终归一化状态和实际逐步贪心结果，完整因果重算只用作诊断。
- 训练的额外适配见 `instrument.py`。使用实际 NEXTN 旋转缓存的前 4,096 行及服务端缩放，所有训练位置均在该范围内。RMSNorm 将 FP32 计算结果乘权重后才转换回 BF16。两组均应用同一适配。训练保留 FP32 可训练主参数、BF16 前向矩阵和全词表交叉熵。R4 链内的历史键值、隐藏状态均可传梯度。S1 将四个位置分别以真实目标历史预测。
- 第一枚未知位置为 b 时，输入为 h[b-2] 和 ids[b-1]，历史只含更早位置，当前行可见自身。S1/R4 的文档、起点和标签完全配对。使用末次更新，不按评测起点选择权重。

## 私有复跑命令

先按[部署准备](../README.md)恢复固定文件，再在仅本用户可读的新目录执行，复制本代码并准备上述依赖。仅在完成本地模型代码审查、权重与主机身份核实后运行带 reviewed 的命令。先用 tmux 开持久会话。后续各步骤均串行，持有同一物理 GPU 锁。`PROJECT` 指仓库根目录，命令中的 `OPS` 指本次新建的私有工作目录。

```bash
set -euo pipefail
umask 077
cd "$OPS"
mkdir -p results ops private cache raw
source base.sh
cp fixed/{assets.json,inputs.csv} results/
cp "$(dirname "$SOURCE_RUN")/kda_draft_quality_20261220_1429/private/inputs.json" private/
python - <<'PY'
import csv,hashlib,os,pathlib
with open("private/checks.log","x") as out:
 for r in csv.DictReader(open("fixed/weights.csv")):
  f=pathlib.Path(os.environ['P2_TARGET'])/r["name"]
  with f.open("rb") as h: assert hashlib.file_digest(h,"sha256").hexdigest()==r["digest"]
  print(r['name']+": OK",file=out)
PY
echo 0 > private/weights.rc
(cd Ling_KDA_FastMTP && sha256sum -c SHA256SUMS && "$PY" test_training.py && "$PY" panel.py "$P27" --keys "$RUN/anchors.csv" > "$RUN/base_audit.json")
(gpu && "$PY" reference.py --target "$P2_TARGET" --base "$BASE" --reviewed-local-model-code) > ops/reference.log
tail -1 ops/reference.log > results/reference.json
"$PY" prompts.py
"$PY" deploy.py
bash stage.sh AR cap2 A1 features
"$PY" audit_data.py
bash stage.sh A serv1 B service
(gpu && "$PY" locate.py ops/serv1)
(gpu && "$PY" reference_norm.py ops/serv1)
mv results/service.json results/service_before_norm.json
(gpu && "$PY" service_check.py ops/serv1)
sha256sum *.py *.sh src/*.py src/single.sh Ling_KDA_FastMTP/*.py > ops/train_version.sha
bash finish.sh all
"$PY" archive.py final
```

采集断点以文档签名、特征摘要和输入摘要核对，换新的尝试名。训练没有组内恢复。训练完成而同前缀阶段中断时，确认进程已退出后在原目录用 `bash finish.sh eval v2` 复核并补缺，使用新的版本后缀避免覆盖。三头独立加载，首个有效锚点还测 1、3、5 枚。到达锚点时封存 15 枚哈希再送入目标。锚点之间若只差一个位置，沿用上轮已验证的回滚后单位置对齐操作，正式 15 枚候选从未使用参考 token。每条链均核对目标 argmax、首拒前缀、实际提交、状态恢复以及完整 A1 输出。

## 本地复算

在仓库根目录运行 `python3 -B deployment_variants/20261220/kda_fastmtp_20261220_1633/verify_tables.py results/kda_fastmtp_20261220_1633`。全套速度与离线回放检查见[复算入口](../README.md)。[实验报告](../../../results/kda_fastmtp_20261220_1633/REPORT.md)

## 自然生成与离线复核

只有核对同前缀质量后才建立 results/go_speed.json，本次对照为 A 和 R4。每次加载单独预热，固定 k 的顺序随题和重复改变。换头使用独立引擎。采集和汇总使用私有服务器的 tmux 会话。测速使用 v2 回执，v1 在加载收据检查时终止，未产生计时样本。后处理在测速成功后运行，按 1～15 枚回放时只使用既有同折的 C5-11 决策和参数，不重拟合。自然生成与事后上限分别存档。

```bash
# 在已核验质量并决定复现原定 A、R4 对照后，使用同一实验的公开选择记录。
cp "$PROJECT/results/kda_fastmtp_20261220_1633/go_speed.json" results/
bash speed.sh v2
bash post.sh v1
cat ops/live_status.json
tail -3 ops/progress.log
cat ops/speed2.rc ops/post1.rc
```

如果失败，先看最后一条相应的 engine.log。确认对应作业已经退出并排除故障后再使用未用过的尝试名。例如 `bash speed.sh v3` 只补缺失计时，`bash post.sh v2` 接续后处理。若作业仍在运行，勿重复启动。最终报告保存在私有运行目录的 results/REPORT.md。
