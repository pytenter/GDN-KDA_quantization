# kda_draft_quality_20261220_1429 的 CPU 核验

从仓库根目录运行。使用原有 [P2.7 公开基线](../../../results/kda_mtp_p26_p27_20261219_1012/README.md)，无需权重。

```bash
python3 -B deployment_variants/20261220/kda_draft_quality_20261220_1429/verify_quality.py results/kda_draft_quality_20261220_1429
```

[实验结果](../../../results/kda_draft_quality_20261220_1429/README.md) · [全批次复算与依赖](../README.md)

## 在已授权的部署上复跑

每次复制本目录到全新的私有工作目录，只读挂载既有的 Ling 目标和 A 的 MTP 文件。需要与上一轮一致的项目版 SGLang 0.5.19、CUDA 12.8、Torch 2.9.1、Triton 3.5.1、Transformers 5.12.1。SOURCE_RUN 指向已有的七方法私有运行根目录，P27 指向原 P2.7 目录。前者提供 env.sh、原锁、模型、设备身份和权重检查清单，后者提供 private/inputs.json。不要对其他队列调用 handoff.py。该脚本只用于本次已完成的队列交接，正常复跑不需要它。

先准备官方 [UBTree 参考实现](https://github.com/inclusionAI/ubtree/tree/ac8e77187d63d4996e2994f2eaec4ba6acedf00a)。可直接放入已核验的只读副本，不安装官方 SGLang。

```bash
umask 077
mkdir -p private results raw ops cache models
git clone --filter=blob:none --no-checkout https://github.com/inclusionAI/ubtree.git upstream
git -C upstream checkout ac8e77187d63d4996e2994f2eaec4ba6acedf00a -- training/specforge
source runtime.sh
bash fetch.sh
python prepare.py heads
python prepare.py main
python -uB src/dflash_adapter.py --cpu
tmux new-session -d -s ling-quality 'bash queue.sh fresh AR A D B C >ops/dispatch.log 2>&1'
```

`fixed/sources.json` 记录原始仓库和镜像固定版本。A 及 42 个目标文件要逐一核验。B/C 的实际提取器使用匹配的 ModelScope 分片元数据和 HTTP Range，只下载第 24 层所需区间。各区间、文件头及 403 个张量均有摘要。没有把未下载的完整分片写成已二次散列。D 校验完整 SHA。实际运行先单独运行 `bash one.sh AR ar1 A1 quality`，完成后用 `bash queue.sh v1 A D B C`。执行前确保选择了原 GPU 0、未占用，且独立临时内存有约 12 GiB 以上余量。每次新启动采用新的尝试名。以原子回执和完整性检查为准，先看 ops/queue.tsv、退出码、日志和 raw 各子目录。重新进入同一工作目录时用新的尝试名，例如 `bash queue.sh retry2 AR A D B C`，不重复已封存的题目。若临时内存数据丢失，先在新目录恢复 A 的特征采集并按原哈希校验，不能伪造特征。

主队列实际正常退出后串行执行下列诊断及独立复算。原始特征和候选不得传出授权机。

```bash
source runtime.sh
python diag/build.py
bash diag/run.sh ar ar-proof1
bash diag/run.sh kv kv-proof1
python -uB export_private.py
python -uB support.py private
cp ops/ar-proof1/check.json release/ar-proof.json
cp ops/kv-proof1/check.json release/kv-proof.json
python analyze_quality.py release
python support.py release
python verify_quality.py release
```

初选器、评测器与原共享环境均未修改。新增的 worker 和 runner 仅在本目录中加载。原生探针在目标验证之前封存候选。D 仅读取按前缀截取的五层 BF16 特征和已知锚点。离线统计由 export_private.py 在候选已经封存后完成。
