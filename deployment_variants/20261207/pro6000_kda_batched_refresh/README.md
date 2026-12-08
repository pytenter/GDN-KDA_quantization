# Ling 2K 采样行 F 的 GPU 批量刷新

沿用 PRO 6000 上的 Ling-3.0-tiny、BF16 KV、TP1、三步 NEXTN、四位置目标验证和作者 LeapQuant rank-4 INT8 W16。F 的草稿预算始终为 2,048，包含 1,024 个最近位置与 1,024 个选中的远端位置。目标仍读取完整历史。初选复用原来的 64 个观测 query，生成期仍每新增 128 个已提交位置刷新。

`batched_refresh.py` 在同步调度下用现成的 CPU 序列长度上界做保守跳过，精确到期判定与下一次刷新游标由 GPU 持有。`batch_rank.py` 让同轮实际到期请求共用打分、全头归一化和稳定选块的 kernel 调用。打分直接用目标页表读取已接受因果历史，保持短尾块按实际 token 数取均值。草稿 Graph 消费写入固定缓冲区的逻辑索引，现有草稿页表负责映射。旧路径逐个请求传回接受长度的同步在固定批次刷新中消除。批次成员变化时先保存幸存请求的精确 GPU 游标，再使用原接入路径。

`check_rank.py` 覆盖同轮多行、空队列、平局及短尾块优先。真实请求验证对每次到期更新用旧评分器核对选位和未到期请求的未变状态。`shadow_replay.py` 从同一份实时 KV、位置及目标 logits，分别以两套选位复跑候选与原生贪心接受。独立自由运行的输出和接受长度同时保留，用于识别刷新前已经存在的轨迹差异。

## 复现命令

在原 PRO 6000 上复用已有冻结源码。代码、校验和计时各输出到新运行目录。

```bash
out=run/pro6000_kda_batched_refresh_20261207
prev=run/pro6000_kda_stage0_profile_20261207/source
mkdir -p "$out/source"
cp -a "$prev/"{pro6000_batch64,pro6000_vllm_lq,pro6000_vllm_lq_fast_f,pro6000_kda_f_optimized,pro6000_kda_stage0_profile} "$out/source/"
cp -a deployment_variants/20261207/pro6000_kda_batched_refresh "$out/source/"
task="$out/source/pro6000_kda_batched_refresh"
bash "$task/launch.sh" "$out" fixture
bash "$task/launch.sh" "$out" qualification
bash "$task/launch.sh" "$out" shadow
bash "$task/launch.sh" "$out" profiles
```

填入上述各阶段的实际目录。正式计时采用同一批 64 条冻结输入与 64 轮满批解码，关闭比较和计时探针。每组做三轮交错配对。

```bash
fixture="$out/qualification/rank-本次记录.json"
proof="$out/qualification/本次目录"
shadow="$out/shadow/本次目录"
w16=run/pro6000_kda_f_optimized_20261207/qualification/rollback/1796641935669052877/gpu.json
bash "$task/launch.sh" "$out" formal --prior run/pro6000_batch64_20261207 \
  --fixture "$fixture" --proof "$proof" --shadow "$shadow" --w16 "$w16"
python3 -B "$task/refresh_suite.py" "$out/formal" report
```

`refresh_breakdown.json` 是独立 CUDA event 诊断。`formal/timing.csv` 和 `formal/paired.jsonl` 是正式结果。每条有效计时核对输入哈希、实际满批、W16 路径、目标与草稿 Graph，续跑时复核已完成的收据。
