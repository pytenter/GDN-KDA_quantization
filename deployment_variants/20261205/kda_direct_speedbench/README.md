# Ling · SPEED-Bench 32K 三路配对

`FP_AR` 为原生 FP32 Triton KDA 普通解码。`DIRECT_AR` 为 LeapQuant rank-4 INT8 W16 直接读出普通解码。`DIRECT_F` 将同一直接读出绑定到上一轮 F 的普通状态和四位置候选状态。F 的线性验证、提交和选择器使用冻结的原实现。目标的完整 MLA 历史和 BF16 权重、BF16 注意力 KV 用于三组。

数据、提示 ID、原 token 哈希和原计时表哈希见 `fixed_prompts.json`。每个进程在模型加载前重算 16 条输入 token 哈希。两卡均使用历史 F 的 CUDA Graph、SGLang 0.5.19 和确定性推理设置。普通解码组从启动参数移除 NEXTN 参数。均关闭 prefix cache，贪心解码，遇 EOS 停，最多 1,024 个新 token。计时区间从第一批流式 token 到请求结束，分子扣除第一批 token。TTFT 和整题时间单独保存。

`speedbench_overlay/` 保存与实机源码哈希一致的计时、排序、索引与普通解码适配文件。准备脚本使用这些源码及仓库里的直接读出内核，仍需要原实验输入资产、F 的启动清单和站点运行环境。公开的单 RTX 4090 基线及 KV-only 配对结果见 [结果目录](../../../results/kda_kvonly_prefill/)。

## 执行

在每个部署节点传入本机路径。保留历史 F 封存目录；它提供冻结的启动参数、提示和选择器。此前 FP32/W16 配对目录提供相同 checkpoint 的普通解码绑定。开始前用设备索引获取 UUID，然后定位该卡上已有的正式 F 尝试目录。

```bash
variant=deployment_variants/20261205/kda_direct_speedbench
bash "$variant/prepare.sh" "$previous_speedbench" "$previous_formal_f_attempt" "$previous_w16_profile" "$new_run"
export DIRECT_GIT_BASE="$(git rev-parse HEAD)"
export SPEED_GPU="$(nvidia-smi -i "$selected_device_index" --query-gpu=uuid --format=csv,noheader)"
# Export KDA_DEPLOY_ROOT, KDA_RUNTIME, KDA_SGLANG_SOURCE, CUDA_HOME, CC,
# CXX and RECURRENT_STUDY_ASSETS from the admitted runtime.
bash "$variant/launch.sh" "$new_run" card_1 all
```

在另一节点使用 `card_2`。两节点分别按 A/B/F 和 F/B/A 执行。先做独立 F 资格测试。普通解码在其各自的正式引擎启动后，用排除在计时外的短提示确认内核与图重放。所有组还沿用原来的长提示预热。资格测试可用 `qual` 独立执行，`formal` 可重新跑全部正式配置，`one DIRECT_AR` 可执行单组。

使用本项目已验证的 SSH 连接下载闭合尝试。下面命令在本机运行两次，分别设定 `node`、`remote_run` 和 `slot`。每次会收集当前尝试中退出码为 0 的组。

```bash
mkdir -p "$collected_run_directory/$slot"
ssh "$node" "cd '$remote_run' && python3 -" < "$variant/collect.py" |
    tar -xz -C "$collected_run_directory/$slot"
cp "$variant/fixed_prompts.json" "$collected_run_directory/"
python3 "$variant/summarize.py" "$collected_run_directory"
```

每条的 `result.json` 留存生成 token 以便核对首处分叉。导出的 `timing.csv` 保存 token 数和哈希，`paired.jsonl` 保存逐对比值和首处分叉。 `manifest.json` 保存两张卡的实际启动参数、源码哈希和 F 资格证据。
