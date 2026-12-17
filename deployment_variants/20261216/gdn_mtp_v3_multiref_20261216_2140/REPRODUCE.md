# 多参考轨迹先导实验复算

本轮代号为 gdn_mtp_v3_multiref_20261216_2140。工作树基点为 661aa79a7c4fa2cb0111a2b64b2b7d6b6106e00a，包含实际未提交的 GPU 部署，重建以本轮 sources.json 和哈希核对为准。不要用旧公开版本替换工作树。三个目录分别为 deployment_variants/20261216、run 和 results 下的同名子目录。前者放源代码，第二个放私有输入、日志、输出和分支收据，最后一个放脱敏表格。原生请求文件带有 token 序列，不要对外发布。

## 离线复算

需要已有的本地环境和已授权的历史收据。脚本默认关闭 Python 字节码缓存。GPU 输出完整以前，汇总只读取两个设备均通过完整性核对的阶段。高熵 64 题仅先导，所有后续留出题均不得用于预热。

```bash
cd GDN-KDA_quantization
export TAG=gdn_mtp_v3_multiref_20261216_2140
export ROOT="$PWD"
export X="$ROOT/run/$TAG" M="$ROOT/deployment_variants/20261216/$TAG"
export P="$ROOT/run/gdn_query_state_reader_20261213T0556Z/.analysis-env/bin/python"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$M"
"$P" verify_ledger.py "$ROOT/run/gdn_mtp_v3_gpu_pilot_20261216/out" natural
"$P" future.py
"$P" finish.py
"$P" recheck.py
```

公开精简归档不含问题、答案、完整输出、未公开权重及原始日志。只靠精简文件可以复算题级吞吐、权重分解和预算分配的聚合，不足以核对原文或重放完整模型。受控私有路径的 P0 原始输出由 p0.py 逐条复算。原始数据的核验和预分层脚本是 panel.py，冻结后不再重新抽题。config.py 绑定既有训练权重与旧训练网格阈值，build.py 组装覆盖层。CPU 决策核对应在冻结副本单独执行 R="$X" "$P" "$X/src/parity.py"。GPQA 判题在 192 条输出均持久化之后进行，关闭思考后把模板已有的结束标记与生成串拼接，再用原判题器抽取最终选项。

## 远端执行与断点

以下命令供原始私有冻结目录使用。使用公开副本时请先按 [公开复算说明](README.md) 核对环境和哈希，设置 GDN_DEPLOY_ROOT，避免用公开目录覆盖历史归档。

冻结的 gzip 包 initial.tgz 与依次应用的增量包保存在私有归档。启动目录需已有上一轮 SGLang 环境、模型、ops/hardware.csv 和预热清单，使用原两张普通 4090，GPU UUID 与首次部署一致。复跑使用新目录，历史输出和失败记录保留。检查环境后运行以下命令。已有资格记录时不要再次运行 q.sh。

```bash
cd "$BENCH_DIR"
sha256sum --quiet -c freeze.sha256
python3 -B -c 'import driver; driver.preflight()'
tmux new-session -d -s mr446qual -c "$PWD" 'bash q.sh'
tmux new-session -d -s mr446 -c "$PWD" 'python3 -Bu driver.py >>driver.log 2>&1'
```

中断后只恢复 driver.py。它获取整个队列锁，先检查资格返回码，再按设备检查已存任务。每个子任务由 run.sh 校验物理 UUID 和空闲显存后取得单卡锁。已成功且通过验证的请求不会重复生成。单次任务形如 bash run.sh 0 smoke 0。分支点以真实生成量和前缀哈希匹配，整个配对块原子落盘，写完再继续原轨迹。无收据时不算完成。失败修复应保存原目录、首因、脚本哈希后隔离重试。

## 正式确认隔离

future.py 无参数时只校验留出清单哈希及题数，不访问题文或生成。独立正式研究还要冻结含哈希、样本量和质量终点的确认文件。将其作为 --approval 参数只能在私有目录准备确认题单，不能启动本轮以外的推理。正式研究应使用新的 run ID、独立题单、相同每题三来源设计和两卡同题测量。该清单不得与本轮先导混合。
