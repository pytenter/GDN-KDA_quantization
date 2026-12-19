# Ling KDA P2 复现说明

本次在单张普通 RTX 4090 上运行，TP1、单请求。代码参考版为 `005f0129d32460c924d3735fe065180c101d36bb`，保留原工作树。单卡名称、环境与实际参数保存在 manifest.json，原始版本记录与权重清单仅在授权目录。此目录是增量部署，需使用现有 SGLang 0.5.19 及模型归档。切勿把包含真实设备与私有路径的启动脚本直接公开。

## 输入与 CPU 检查

`prepare.py` 要求 ROOT 指向原项目，PUBW 指向参考提交的只读树，REF 为上述提交，GRP 为已核对的历史 `kda_target_grouped_verify.py`，RUN 与 OUT 分别指向新建运行目录与结果目录。仅在新目录生成，已有 frozen/ 清单无需再生成。训练排重只用元数据。原张量清单和 32 道曝光输入仅保留在授权目录。

```bash
python3 -B prepare.py
python3 -B cpu.py "$RUN"
python3 -B oracle.py
python3 -B selftest_tables.py
```

在已部署的远端运行目录使用 `src/` 中的脚本。输入准备使用原 Ling 的 Python 环境，CPU 进程设置 CUDA_VISIBLE_DEVICES 为空。先检查 private/weights.sha 中的目标文件，42 项都匹配并退出 0 才允许启动。草稿 SHA256 与模型词表单独检查。已冻结的运行无需重新分词。

## 启动和恢复

```bash
cd "$JOB"
CUDA_VISIBLE_DEVICES='' "$PY" -B src/inputs.py
python3 -B src/monitor.py --watch
```

监控在单独会话运行，已有同名监控时不要重复。每个单卡命令用独立标签，执行脚本通过 UUID 和两个互斥锁阻止重入。检查 ops/ 下的真实退出码，失败后保留目录与首因。最早一轮审计用旧数值、统一数值分开对比。诊断不进入吞吐表。以下顺序用于空白新目录，只有私有模型、输入及环境齐备才能执行。

```bash
bash src/single.sh a1-r01 A1 arref
AR_REF=a1-r01 bash src/single.sh b-i02 B inspect
P2_NUMERIC=original AR_REF=a1-r01 bash src/single.sh b-i03 B inspect
bash src/single.sh a0-q01 A0 qual
bash src/single.sh n3-q01 N3 qual
bash src/single.sh a1-q01 A1 qual
bash src/single.sh n3t-q01 N3T qual
bash src/single.sh b-q01 B qual
bash src/single.sh b-seed01 B audit
REF_PILOT=b-i02 AR_REF=a1-r01 bash src/single.sh b-p01 B pilot v3-speed8-089 v3-speed32-098
cp -n src/qualified.json ops/qualified.json
bash src/offline.sh
bash src/after.sh
```

已有资格收据且无活动进程时，使用同一个 `bash src/offline.sh` 复核签名并补缺。首次必须核对 gate 绑定的所有资格文件。重新启动不会重跑已通过的正式请求。生产路径哈希变化时必须重新审查相关配对，不得手动伪造 gate。A0 与 N3 仅保留历史算术，A1 与 B 使用统一算术。诊断的分数、层级和状态明细留在各自 ops/ 子目录。

## 复算

本地镜像需包含 ops/、raw/，无需下载探针的中间张量。新建脱敏结果目录，拷入 frozen/ 下的 panel.csv、online.csv、protocol.json，以及 inputs.csv、assets.json、reuse_map.csv。生成的元数据 CSV 不含题面和完整作答。下列命令用私有收据检查原始 token、输入哈希和签名。

```bash
export RESULTS="$OUT"
python3 -B diagnosis.py "$MIRROR"
python3 -B seed_check.py "$MIRROR/ops/b-seed01"
python3 -B provenance.py "$MIRROR"
python3 -B extract.py "$MIRROR"
python3 -B branch_export.py "$MIRROR"
python3 -B matched.py "$MIRROR"
bash recalc.sh "$OUT"
```

在 src 目录仅复算公开结果时可执行 `bash recalc.sh "$OUT"`。使用 Python 3.12、NumPy 1.26.4 和 matplotlib 3.10.6。逐轮详情文件按自然请求逐行压缩，AR 每轮仅推进一枚。特征只来自未计时分支。自适应上限在同一批前缀上最大化总提交除以总时长，留出时钟仍使用事后接受信息。
