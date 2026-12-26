# 双 RTX 4090 正式实验代码

[完整结果与论文表](../../../results/gdn_formal_4090_20261225_135850/) · [部署说明](GDN_Formal_4090/README.md) · [正式队列](GDN_Formal_4090/jobs.csv) · [控制器](GDN_Formal_4090/runtime/code/window_policy.py)

基于 `d212a163265c71e4757d1772ff93dac642b896c9`。本目录保存双卡测量时使用的运行包和单独的统计复核脚本。运行包清单 SHA-256 为 `4ff3531751f8c3101907eaed6144c366e76f38a42386b1431951ed86e6427c7f`，与服务器已核实的源码清单及结果包 `design.json` 中的 `source_package` 一致。

## 无 GPU 复核

从本目录执行，需 Bash、Python 3.10+、NumPy 1.22+ 和 sha256sum。分卡复核写入独立临时目录。

```bash
set -eu
sha256sum -c CHECKSUMS.sha256
here="$(pwd)"
result="$(cd ../../../results/gdn_formal_4090_20261225_135850 && pwd)"
(
  cd GDN_Formal_4090
  unset PREVIOUS
  sha256sum -c CHECKSUMS.sha256
  python3 -B plan.py
  python3 -B selftest.py
)
(
  cd "$result/GDN_Formal_4090_Results"
  sha256sum -c CHECKSUMS.sha256
  python3 -B recompute.py
)
(
  cd "$(mktemp -d)"
  python3 -B "$here/check_public.py" "$result/GDN_Formal_4090_Results"
  cmp PAIRED.zh.md "$result/PAIRED.zh.md"
  cmp paired_by_card.csv "$result/paired_by_card.csv"
)
```

`GDN_Formal_4090/oneclick.sh` 为私有部署的入口。需要原始部署、冻结控制器、模型及已授权输入。已发布的吞吐和逐轮记录可在 CPU 上复算。在线原始文本和逐 token 核验只在授权机完成。编译论文表时请将结果包内的 TeX 源复制到新目录，使用 pdflatex 的 `-no-shell-escape` 选项编译两次。
