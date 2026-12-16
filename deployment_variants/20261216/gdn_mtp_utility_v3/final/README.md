# Utility-v3 三轮正式结果复算

[三轮报告](../../../../results/gdn_mtp_utility_v3/final_20261216/README.md) · [逐请求数据](../../../../results/gdn_mtp_utility_v3/final_20261216/requests.csv) · [最终运行配置](../../../../results/gdn_mtp_utility_v3/final_20261216/manifest.json) · [复算脚本](recompute.py)

## 公开数据复算

在仓库根目录运行。已验证使用 Python 3.12 和 NumPy 2.3.5，无需模型、媒体文件或 GPU。脚本复用仓库内的原始统计函数，不启动推理。可选参数 `--out` 接受一个尚不存在的目录，生成独立的汇总 CSV。

```bash
python3 -B deployment_variants/20261216/gdn_mtp_utility_v3/final/recompute.py
shasum -a 256 -c results/gdn_mtp_utility_v3/final_20261216/SHA256SUMS
```

脚本核对 24 批设备及配置、8,064 条唯一记录、上次 7,168 条快照、输入哈希、同卡配对、停止和提交计数。重建原始 CSV 的换行和列序来验证服务器哈希。随后复算 28 个吞吐点、183 个分层结果、222 项配对结果、12 项分轮吞吐和 8 项停止分组。分叉表核对 7,488 个配对的输出摘要、一致性、长度和首次分叉位置边界。公开文件未含生成 token 序列，无法单凭摘要重新定位第一个不同的 token。

统计口径见 [stat3.py](../../../20261215/gdn_mtp_utility_v3/stat3.py)。以题为单位重采样 10,000 次，并做双侧配对置换检验。11 项主要比较跨两档共同执行 Holm 校正，其他比较的 holm 列留空。报告中固定深度比较的正向描述基于未校正区间，不属于 11 项校正检验。

## 原实验实现和第三轮对应关系

服务器使用的 96 份代码文件逐个比对了[源码清单](../../../20261215/gdn_mtp_utility_v3/sources.json)中的 source_sha256，全部匹配。公开版本的环境路径参数化差异由 public_sha256 记录。沿用[模型与环境说明](../../../20261215/README.md)及[部署步骤](../../../20261215/gdn_mtp_utility_v3/README.md)。

- [间隔决策](../../../20261215/gdn_mtp_utility_v3/decide3.py) · [草稿分派](../../../20261215/gdn_mtp_utility_v3/dispatch3.py) · [推理入口](../../../20261215/gdn_mtp_utility_v3/online3.py) · [双卡调度](../../../20261215/gdn_mtp_utility_v3/drive3.py)
- [冻结对照](../../../20261215/gdn_mtp_utility_v3/freeze_control3.py) · [逐批核验](../../../20261215/gdn_mtp_utility_v3/audit3.py) · [制表](../../../20261215/gdn_mtp_utility_v3/report3.py) · [绘图](../../../20261215/gdn_mtp_utility_v3/chart3.py)

以下命令用于已有完整私有依赖的独立运行副本。原始模型、冻结控制器、分片计划、输入和运行时另行准备。先按上面的部署步骤准备原始环境并设置 RUN3。每张卡按对应顺序执行。核心题三次重复此前已完成，最后新增的 896 条为扩展题第三次重复，命令中从 0 编号。不要在已有结果目录中执行生成命令。

```bash
cd "${RUN3:?}"
for device in 0 1; do
  task="extend-r2-g${device}"
  modes=(ar online)
  if [ "$device" = 1 ]; then modes=(online ar); fi
  for mode in "${modes[@]}"; do
    tag="$mode-$task"
    DEVICE="$device" QUAL_CAP=180 TASK="$task" bash src/job3.sh "$device" "$tag" "$mode" --tuning fit/final-controller.json --repeat 2 || exit 1
    (source src/env.sh && "$python" -B src/audit3.py "$tag" "$task") || exit 1
  done
done
```

示例按卡顺序重放，正式运行时两个独立进程并行，均为 TP1、batch 1。原始 24 个批次及依赖齐备时执行以下全量汇总。extend 在统计代码中合并核心和扩展两批题。

```bash
cd "${RUN3:?}"
source src/env.sh
"$python" -B src/stat3.py extend
"$python" -B src/report3.py all
```
