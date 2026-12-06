# GDN LeapQuant rank-4 W16 的 AIME26 运行入口

`source/formal.py` 使用 [双卡共享后端](../dual_4090_long_decode/) 的 `gdn_leap.py` 和 `leap_codec.py`，在 A 普通解码、B 完整草稿历史 NEXTN 和 D 动态 RIFT NEXTN 上运行 Canonical30 的 seed 1、2。部署清单 `plan.json` 保存分卡、题号及顺序。两个投机配置使用 CUDA Graph 和完整目标验证历史。D 的活跃草稿历史预算为 4,096，其中最近位置为 2,048。旧块长 128，评分使用 64 个草稿 query，每 128 个已提交 token 更新。

## 站点复现

使用具有冻结 Qwen3.5-9B、AIME26 输入协议、评分器及历史 C128 配对表的原运行布局。软件版本与两份原始 SHA 清单见[结果清单](../../../results/gdn_leapquant_abd/manifest.json)。将本站的源模板、GPU UUID、运行时和模型路径渲染到独立运行目录。在生成实际站点的 `SOURCE_SHA256SUMS` 和 `BACKEND_SHA256SUMS` 之前核对原件。[通用站点部署说明](../README.md)

每张卡从独立 Shell 启动相应槽位。两个启动进程均退出后调用汇总程序。

```bash
bash source/run.sh 0
bash source/run.sh 1
bash source/finalize.sh
```

本轮新增的 `source/export_public.py` 在 CPU 上核验运行源码、轨迹哈希、评分哈希和真实退出状态。给它传入正式运行、共享后端及实际 SGLang 工作树的目录即可导出公开结构。

```bash
CUDA_VISIBLE_DEVICES='' python3 source/export_public.py "$run" "$backend" "$sglang_source" > export.json
```

[公开结果](../../../results/gdn_leapquant_abd/README.md)包含逐题评分、配对以及 A 和投机验证的采样口径。
