# AIME26 表一的 LeapQuant 完整草稿和 2K 目标引导

GDN 和 KDA 的第 5 组使用完整草稿历史，第 6 组使用 2,048 个草稿历史位置。两组的目标递归状态均使用原坐标 LeapQuant rank-4 INT8 W16。检查点含 INT8 残差、两轴 FP32 scale 和 rank-4 FP16 因子。NEXTN 使用 3 个草稿步、top-1 和 4 个验证位置，目标验证读取完整历史。

2K 组首次使用已提交的草稿 query 选位，之后每 128 个已提交位置用目标最后一个全注意力层的最后已接受 query 刷新，保留 1,024 个最近位置和 1,024 个远端位置。GDN 使用已验证的按头索引内核，并处理 AIME 短题面在生成中首次跨过预算的情况。KDA 复用原生 W16 实验中的草稿选位代码和历史 LeapQuant 投机实验中的压缩态验证器。

各模型复用核验过的 60 条 LeapQuant-B 历史结果。每模型新增 B 的 seed 3 共 30 条，F 的 seed 1–3 共 90 条。题号、种子、采样、EOS 和输出上限沿用正式 AIME26 协议。GDN 的上下文为 82,432，KDA 为 262,144。

## 运行

将这些 Python 文件和 `SOURCE_SHA256SUMS` 部署到独立运行目录的 `releases/<sha256>/`。`BASE` 指已有模型和实验的站点目录。`RUN` 指独立的新实验目录。`SITE` 对 GDN 为 `0` 或 `1`，对 KDA 为 `a`、`b` 或 `c`。KDA 的已核验 `reused-B.json` 从保存历史 B 的站点导出后按 SHA 拷贝到其他两站。

```bash
python -B history.py "$MODEL" "$BASE" "$RUN/reused-B.json"
python -B owner.py plan "$MODEL" "$BASE" "$RUN"
python -B owner.py gate "$MODEL" "$BASE" "$RUN" "$SITE"
python -B owner.py run "$MODEL" "$BASE" "$RUN" "$SITE"
python -B owner.py status "$MODEL" "$BASE" "$RUN" "$SITE"
```

`owner.py` 使用原任务的 GPU 锁，记录真实 worker 退出和显卡释放。`gate` 检查 CUDA Graph、压缩检查点字段、四种接受前缀跨 W16 写回时的状态和读出，并在 2K 前后核对 B/F。正式输出按站点、配置、题号和 seed 保存于 `endpoints/`。逐题评分单独用空 CUDA 设备的进程执行，使用原 FrozenV4 评分器。`plan.json` 和逐题收据供统计时区分历史复用与新跑结果。

## 已冻结的六组配置

正式复跑使用 [冻结清单](TABLE1_CONFIG.lock.json) 中绑定的部署版本。清单固定六组的目标状态格式、采样参数、题号与种子、DAMP16 保护名单及 LeapQuant 源码哈希。第 4、5、6 组共用已经核对过的 rank-4 检查点编码与 W16 内核。KDA 普通解码保留原记录的 0.80 静态显存预留比例，B、F 沿用 0.82，两者的上下文均为 262,144。

复跑前在目标站点校验冻结文件和对应运行代码。验证输出包含该站点锁定的 `owner.py` 路径，可供上述命令使用。

```bash
python -B verify_frozen.py "$MODEL" "$BASE"
```

GDN 的 B、F 在两张卡上已有新版本实卡资格收据。KDA 三站已完成部署和 CPU 绑定核验，恢复运行时由 `owner.py` 先完成 B、F 的实卡资格检查。
