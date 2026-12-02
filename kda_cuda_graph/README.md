# Ling KDA 单步 CUDA Graph

沿用 176K 队列的 checkpoint、题目、种子、采样器和物理状态布局。SGLang 在每道题的真实 prefill 之前，装好该题的状态缓冲后捕获 batch size 1 的完整 GPU decode forward。实际 prefill 仍走原来的路径，并把末态写入该图使用的固定地址。换题时释放上一张图、清除卷积状态并重新捕获。采样、停止判断、结果归档沿用原实现。

混合配置跨 token 保存 FP16 保护区、INT8 编码和 scale。FP 对照继续保存 FP32 状态。每层在图内写回后更新一个设备计数器，在题目完成时检查 18 层计数是否逐层等于实际重放次数。

## 运行入口

在相应设备的原 176K 工作目录运行。租机两张卡的工作目录分别是 `/srv/recurrent-rental/kda-176k-20261201/slot0` 和 `slot1`，Ling 是原项目的 `cohorts/kda_176k`。以下命令用原设备启动脚本的环境，`GRAPH_DIR` 指向部署的 `kda_cuda_graph` 目录。

```bash
graph_run() {
    local setup
    setup=$(sed '/^if \[\[ "\$1" == fixture \]\]/,$d' kda_fused.sh)
    bash -c "$setup"$'\nexec "$py" -u -B "$@"' "$PWD/kda_fused.sh" "$GRAPH_DIR/graph_run.py" "$@"
}
graph_run qualify
graph_run smoke
```

正式队列由 `switch.py slot0`、`switch.py slot1` 或 `switch.py origin` 读取原分片名单，在当前题评分后接管 GPU 锁。每个请求沿用原来的逐题锁。租机把同卡验证结果送到 Ling，收到匹配该版本的确认后才接新题。复现时选择该 GPU 空闲的时段，避免与正在运行的正式进程共用其工作目录。

## 数据

- `run/kda_cuda_graph/qualification/replay.json` 保存同卡固定 token 对照。12 条轨迹覆盖全部 9 个配置。每个位置比较完整 logits 哈希、采样 token 和 top-1，在 prefill 末态、decode 第 1、16 步及末步比较全部 18 层的持久状态。
- `qualification/speed.json` 保存同一模型进程内配对的 eager 和 graph 测量。96-token 前缀覆盖 9 个配置，4096-token 前缀覆盖 H_row_r_16 与 DAMP16。每次以 8 个 token 热身，再计时 48 个 token，计入采样、有限值检查与逐 token 同步。
- `qualification/smoke.json` 保存 9 组自由生成和原同卡版本的比较。正式输出继续写入原 `run/kda/endpoints/formal`，每条的 `runtime.backend_id` 标明实际执行版本，`elapsed_seconds` 包含本题建图、prefill 和生成时间。租机结果回传至 Ling 后独立在 CPU 复核评分。
