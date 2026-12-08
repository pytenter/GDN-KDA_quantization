# GDN / KDA RULER v1 128K 草稿历史预算扫描

Qwen3.5-9B 和 Ling-3.0-tiny 分别使用本机 GPU 0 和 GPU 1，两张卡都是 RTX 4090，功耗上限 450 W。每个模型 TP1、batch 1，测试 D/F × 2,048、1,024、4,096、8,192 × 100，共 1,600 条。每个预算把题号分成连续的 10 道一组，交替先 D 和先 F。逐题计时从本次请求提交开始，包含 prefill、选择和解码，预热和 CUDA Graph 捕获在请求计时前完成。

两套 tokenized 输入在 `inputs/{gdn,kda}`。Ling 的 token 与原 128K 运行逐字节一致。Qwen 用原 tokenizer 和模板关闭 thinking，在证据之外调整填充文本，保留题号、值、答案前缀和 400 条完整证据。用 `source/freeze.py` 验证全部 token 哈希与跨模型题目匹配。正式输出上限为 128，EOS 正常停止。资格检查使用额外的 32K 原始长生成提示，记录下一轮实际读取了刷新后的历史。

服务器根目录

```sh
cd $RECURRENT_STUDY_ASSETS/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128/run/ruler_128k_dual_budget_20261206
python3 -B source/freeze.py
python3 -B source/observe.py
```

在现有两路都已退出且卡空闲时，按运行收据中的同一参数续跑。启动器使用 GPU 专属锁，复核已有结果和前序资格收据，只生成缺失或校验失败的条目。后台会话名称固定，每个模型、配置和分组有独立目录。

```sh
tmux new-session -d -s ruler128k-kda-20261206 "cd '$PWD' && bash drive.sh kda"
tmux new-session -d -s ruler128k-gdn-20261206 "cd '$PWD' && RULER_GDN_CPU_OFFLOAD_GIB=4 bash drive.sh gdn"
tmux new-session -d -s ruler128k-report-20261206 "cd '$PWD' && bash finalize.sh > report/finalizer.log 2>&1"
```

GDN 在全显卡驻留模式下，原始 BF16 目标与草稿 KV 的实测池为 84,139，低于正式窗口。该次只做容量检查。资格检查通过加载后对部分 GDN MLP 权重启用 SGLang 的 CPU offload。搬运量为 4,429,185,024 字节，目标与草稿 BF16 KV 池实际为 131,584 位置。对同一短输入中首次验证的 993,280 个 logits，全显卡驻留与 offload 实测逐值一致。四档 GDN 都使用同一 offload 配置，搬运开销计入每条结果。两个模型的绝对耗时不直接作同架构对比。

`qualification/` 保存 D/F 初选一致、真实草稿 KV 读取、目标验证完整上下文和实际刷新证据。正式结果保存在 `cases/`，按 `protocol.json` 哈希绑定。历史 32K 刷新对照和旧 KDA 128K C/D 质量单独归档。只有正式计划中的新收据进入 1,600 条分母。
