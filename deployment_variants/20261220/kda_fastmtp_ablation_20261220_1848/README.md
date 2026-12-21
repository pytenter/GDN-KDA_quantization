# Ling-3.0-tiny 原生 MTP 递归训练消融

[实验报告](../../../results/kda_fastmtp_ablation_20261220_1848/REPORT.md) · [部署准备](../README.md)

以原四步训练的私有归档为起点。原始工作树 HEAD 为 `661aa79a7c4fa2cb0111a2b64b2b7d6b6106e00a`。ZIP.sha256 记录原参考包摘要，package/ 只包含公开代码与训练网格。先按上级部署说明准备工作目录，配置 FZ、SPARE_UUID 和 KDA_DATA_ROOT。

## 任务边界

训练只读原 A1 逐步采集的 512 篇 OASST1 训练文档、64 篇开发文档和 446 原计划。读取原来的服务 RoPE 表与 RMSNorm 适配。固定训练 256 次更新，记录相同标签的重复数。服务只读 32 道曝光题和 246 个有效起点。前一轮 A1 的输出用于生成完成后的核验。训练展开 R 与服务深度 k 独立。

base.sh 锁定新 GPU 的完整 UUID 并复查与已登记槽位的关系。runtime.sh 读取原推理环境，复用原 SHA 校验的目标和 tiny-base MTP。部署不改共享运行时。使用新端口 39871、独立 CUDA 缓存及 GPU 锁。原运行 `raw/AR`、`private/probe`、`private/rope.pt`、`private/inputs.json` 只读。权重写入新建的私有内存盘，进度同步至持久盘。内存盘重启会丢失，应使用导出与回执校验后恢复。入选新权重另备份到本机数据盘。

## 可复跑命令

仅在已部署相同的 SGLang 0.5.19 环境、存在原始归档和已核实空闲物理卡时运行。首次创建使用新的私有目录名。建议使用 tmux。每个步骤退出码需为 0。

```bash
set -euo pipefail
umask 077
bash setup.sh
bash preflight.sh >ops/pre.log 2>&1
echo 0 >ops/pre.rc
bash train.sh preflight
bash train.sh first
source base.sh
"$PY" receipt.py first
bash train.sh all
"$PY" receipt.py all
bash native.sh
sha256sum -c --quiet private/method.sha
"$PY" finish.py
(cd results && sha256sum -c CHECKSUMS.sha256)
python3 status.py
```

断点恢复跳过 setup 和已完成的短测。训练中断重新运行 `bash train.sh all` 和 `"$PY" receipt.py all`，已完成项通过 done.json、权重及开发集原始记录摘要复用。引擎中断用 `bash native.sh` 续跑。每块 32 条按任务书原程序核对时间、输入、输出、权重、UUID 与结束原因，不完整块保留在 .partial 目录。每个已完成块的 engine 链接指向独立原始证据。

## 计算口径

- launch.py 在原始 sweep 外安装受控的共享权重读取、服务端 RoPE 和 RMSNorm 适配，导出前核对冻结矩阵和偏置。receipt.py 复算更新数、文档、标签、损失、梯度范数、学习率轨迹和导出。
- score.py 从候选封存和目标验证记录复算 L15，逐起点核对历史 R4。对齐到抽样位置时可能只需推进一个 token。此时沿用原路径回滚并重验，受控拒绝只用于抵达下一处起点。独立 15 枚探针和自然测速均不使用受控拒绝。
- 每个正式块锁定一个头和 k。预热一条 48 枚上限的长输入，实际自然请求遵循贪心、非思考、EOS 或 4096 枚。独立事件诊断每头、每 k、每长度选一条已知输出超过 256 枚的白名单题，采前 192 枚。诊断耗时不纳入排名。target、accept、commit 等事件可能嵌套，禁止直接相加推算总时间。
- adapter.py 逐块检查 403 个原始张量、18 个运行时映射、18 层 FP32 状态、32 槽、两处 16 路分片和真实 Graph 行数。首包单枚，计时终点为最后一个流式包结束。每条留原始 ns 及实际 token 哈希。
- package/rank_native.py 按题配对、按长度和熵及原折分层抽样 10000 次，每次重新在训练折选 k。两个挑战者各用 97.5% 双侧区间。若不能排除对历史 R4 无增益则保留历史头。结论只适用于已曝光开发集和这张卡。
- 脱敏结果完整后可在本地用 NumPy 运行 `python3 -B deployment_variants/20261220/kda_fastmtp_ablation_20261220_1848/recompute.py results/kda_fastmtp_ablation_20261220_1848 --reference results/kda_mtp_p26_p27_20261219_1012/natural.csv`，独立按整数纳秒复算各折、两档固定 k、综合增益与区间。私有原始记录复核由 finish.py 执行。
