# KDA R8 选深快测与换题复核

**建议保留 Native3。** 两个入围者在初筛中领先，换题后没有确认提速。复核时 S1a100 和 D 各有 4,978 个验证轮，选深和提交逐轮一致。两者都只选过 1、2、3 枚。

| 方法 | 初筛综合解码 | 复核 8K 解码 | 复核 32K 解码 | 复核综合解码 | 复核综合端到端 |
|---|---:|---:|---:|---:|---:|
| S1a100 | +1.878% | +0.165% | −0.169% | −0.002% | −0.060% |
| D | +1.531% | +0.002% | −0.389% | −0.194% | −0.664% |

所有增益相对同卡同题的 Native3。每个卡和长度组合先取总交付量除以总时间，综合取四组比值的等权几何平均再减一。两卡分题，初筛和复核更换了题目及输出上限，结果分别报告。两批合计 400 条请求，在授权环境逐条通过 A1 同长度前缀核验。复核有 6 次自然停止，42 次触顶，初筛 352 次均触顶。完整运行用时 32 分钟。

- [中文报告](REPORT.md)与[离线交互版](REPORT.html)包含全部 44 组、选深分布、判断开销和组件分析。HTML 下载后可在浏览器中打开。
- 初筛可查看[吞吐表](screen/SPEED.md)、[四格速度](screen/rates.csv)、[配置汇总](screen/methods.csv)、[按档统计](screen/band_metrics.csv)和[校验记录](screen/audit.json)。
- 复核可查看[排名](confirm/ranking.csv)、[四格速度](confirm/rates.csv)、[按档统计](confirm/band_metrics.csv)、[题级胜场与重复波动](confirm/strata.csv)和[校验记录](confirm/audit.json)。
- [动作核对](identity.json)统计同题同遍的完整轨迹匹配数。[离线毛收益](offline_checked.csv)基于历史 246 个起点，参照 Segmented3，未扣控制开销。
- [运行入口和复算说明](../../deployment_variants/20261221/kda_r8_quick_qs446_first/)说明依赖和口径。原始请求、逐轮私有轨迹、权重和设备身份留在授权环境。

在仓库根目录运行以下命令，可从已发布数据核对题单、计时汇总和排名，并在临时目录重新生成报告。

```bash
python3 -B deployment_variants/20261221/kda_r8_quick_qs446_first/verify_public.py
```
