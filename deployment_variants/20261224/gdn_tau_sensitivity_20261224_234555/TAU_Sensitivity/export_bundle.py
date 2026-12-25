"""Whitelist public fields. No token sequences, raw identity manifests, or private logs."""
from plan import *
import zipfile
def save(root,rows):
    output=root/'tables'
    jobs=csvread(PACK/'jobs.csv')
    measures='output_tokens decode_tokens ttft seconds decode_seconds rounds proposed accepted decisions one_more depth_hist sync_ns'.split()
    share=[]
    for x,j in zip(rows,jobs,strict=True):
        need(all(x[k]==v for k,v in j.items()),'schedule check')
        share.append({**j,**{k:x[k] for k in measures}})
    bundle={'paired_times.csv':csvbytes(share)}
    for key in ['decode.svg','e2e.svg','REPORT.md','rates.csv','effects.csv','depth.csv','aggregate.csv','best_observed.csv','anchor_check.csv','CHECKSUMS.sha256']:
        bundle['tables/'+key]=(output/key).read_bytes()
    for key in ['plan.py','tau9_spec.py','score.py','recheck.py','recompute.py','panel.csv','jobs.csv','data/source_panel.csv']:
        bundle[key]=(PACK/key).read_bytes()
    bundle['README.md']=("""# TAU 阈值敏感性结果

先看 tables/REPORT.md。保留同目录的两张 SVG。只含已曝光题号、分卡索引、计数、时钟和结果摘要，无原始输入输出、设备标识、权重或绝对路径。估计单位为题，MT 双轮绑定，分层配对重采样 50,000 次。逐项区间用于探索。

在本目录执行以下命令，可复算五份统计表。需要 Python 3.10+、NumPy 和 GNU coreutils。

```bash
sha256sum --quiet -c CHECKSUMS.sha256
python3 -B recompute.py
```

anchor_check.csv 记录历史一致性核查，逐 token 一致性及私有收据审计在原服务器完成。公开数据只支持计时统计复算。请使用 recompute.py，score.py 的命令行入口面向原私有运行目录。
""").encode()
    bundle['CHECKSUMS.sha256']=''.join(sha(bundle[k])+'  '+k+'\n' for k in sorted(bundle)).encode()
    blob=io.BytesIO()
    with zipfile.ZipFile(blob,'w')as z:
        for k in sorted(bundle):
            name=zipfile.ZipInfo('TAU_Sensitivity_Results/'+k,date_time=(2026,12,24,0,0,0))
            z.writestr(name,bundle[k],compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(blob)as z:need(z.testzip() is None and len(z.namelist())==len(bundle),'bundle check')
    put(root/'TAU_Sensitivity_Results.zip',blob.getvalue())
