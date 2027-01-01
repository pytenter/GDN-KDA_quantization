"""Final, allow-listed export. The private phase receipts stay on the original host."""
from pathlib import Path
import os,json,zipfile
import stats
from suite import HERE, STAGES, CARDS, write, tab, load, sha, need
from loadcheck import loadcheck

def fmt(x):return f'{x:+.2f}'
def latex(table):
    lines=[r'\begin{table}[!ht]',r'\caption{\textbf{Component ablations.} Relative changes (\%) in delivered tokens and time per round, DAP calls per 1,000 decoded tokens, and decoding throughput with paired 95\% intervals. S5, Step, and DL denote Static-5, Stepwise, and DraftLatch.}',r'\label{tab:dl_ablation}',r'\centering\footnotesize',r'\setlength{\tabcolsep}{1pt}',r'\renewcommand{\arraystretch}{1.10}',r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrrr@{}}',r'\toprule',r'Model & Contrast & Output & Time & Calls & Tok/s & 95\% CI \\']
    def f(v):return '$'+fmt(v)+'$'
    for i,r in enumerate(table):
        if i%3==0:lines.append(r'\midrule')
        line=[r'\textbf{'+r['model']+'}' if i%3==0 else '', r['contrast'],*map(f,[r[k] for k in ('output','time','calls','decode')]),
              f"$[{r['lo95']:.2f}, {r['hi95']:.2f}]$"]
        lines.append(' & '.join(line)+r' \\')
    lines+=[r'\bottomrule',r'\end{tabular*}',r'\end{table}']
    return '\n'.join(lines)+'\n'

def render(values,drift,tel):
    n=sum(bool(r['changed_fields']) for r in drift)
    lines=['# DraftLatch Table 2 消融复核','',
      '新增正式请求 1,536 条，资格探针 32 条另计。旧批次复用 2,048 条，合计 3,584 条。每个配对组包含 Aligned AR、Static-5、Stepwise、DraftLatch。新增 1,152 条投机输出已由本机逐枚核对本轮 AR。','',
      'MT-Bench 和 GSM8K 使用 4090 D 历史同题计时。SPEED-Bench 8K、RoleBench 和 Arena-Hard v2.0 Creative Writing 使用本轮 4090 计时。每项先按设备从总量计算比值，再对设备及五项任务依次等权取几何平均。区间为 50,000 次按题配对重采样的逐项 95% 区间，仅反映输入抽样波动。','',
      'S5 保留每轮四次决策。Step 预测到下一枚，DL 预测到后两枚并提前锁定。DL / Step 同时改变预测目标与停止规则，不能单独解释为同步开销。正值表示对应指标上升，时间与调用次数的负值表示节省。','',
      '## 合并结果','',
      '|模型|对比|交付 %|轮时 %|调用 %|深度 %|解码 %|95% 区间|端到端 %|','|---|---|---:|---:|---:|---:|---:|---|---:|']
    for r in values['table2']:
        lines.append('|{}|{}|{}|{}|{}|{}|{}|[{:.2f}, {:.2f}]|{}|'.format(r['model'],r['contrast'],*[fmt(r[k]) for k in ['output','time','calls','depth','decode']],r['lo95'],r['hi95'],fmt(r['e2e'])))
    lines+=['','## 逐任务解码增益','', '|模型|任务|对比|解码 %|95% 区间|','|---|---|---|---:|---|']
    for r in values['by_workload']:
        lines.append('|{model}|{dataset}|{contrast}|{decode:+.2f}|[{lo95:.2f}, {hi95:.2f}]|'.format(**r))
    lines+=['','## 验收与限制','',f"- 遥测采样 {tel['samples']} 次，发现多进程 {tel['multi_process_samples']} 次，采样异常 {tel['failures']} 次。峰值显存 MiB {tel['peak_mib']}，最高温度 ℃ {tel['max_temp']}。离散采样可能漏检短暂干扰。",
       f'- 与旧主实验的 384 条 DraftLatch 计数记录对照，{n} 条在输出长度、停止原因或轨迹计数上出现差异。旧批次只作对照，详见 cross_run.csv。计数相同也不能证明跨批次逐 token 相同。',
       '- 两个 RoleBench 输入在模板处理后相同。主结果保留每条原始记录，sensitivity.csv 另列按 79 簇重采样、分硬件和逐项移除结果。',
       '- 工作负载在查看早期对比后选定，题目已用于此前主表。设备型号与任务构成不能分离，结果不支持独立硬件或未见任务泛化。',
       '- Table 1 和 Table 3 继续使用各自的同批数据。本文只提供 Table 2 候选，不会自动修改论文。','']
    if n or tel['failures']:lines+=['**需人工核查跨批差异或遥测警告后再引用。**','']
    return '\n'.join(lines)

def finish(root):
    import verify
    site=json.loads((root/'site.json').read_text())
    tel=loadcheck(root)
    need(tel['samples']>0 and set(tel['peak_mib'])=={'0','1'} and not tel['multi_process_samples'],'missing telemetry or interference')
    new=[]
    for ph in STAGES:
        if ph=='00_qual':continue
        for g in CARDS:
            new+=load(root/ph/('gpu'+g+'.done.csv'))
    keys=list(load(HERE/'jobs.csv')[0])+('audit_ok ids_equal input_tokens output_tokens stop decode_tokens seconds ttft decode_seconds rounds verifies proposed accepted calls depth_hist'.split())
    new=[{k:r[k] for k in keys} for r in new]
    dataset,drift=stats.validate(stats.pinned(HERE/'data/reuse.csv',stats.OLD_SHA),new,
                    stats.pinned(HERE/'jobs.csv',stats.JOBS_SHA),stats.pinned(HERE/'data/reference.csv',stats.REF_SHA))
    tables=stats.analyze(dataset)
    verify.independent(dataset,tables['table2']+tables['by_workload'])
    meta=dict(formal=1536,qual=32,merged=3584,draws=50000,protocol='DL1536-1',tau=0.40,depth_limit=15,devices={'0':'9B','1':'4B'},versions=site['versions'],package=site['package'],
      source='pytenter/GDN-KDA_quantization@6fe1c592c1f0d818a27785cbf8de667ad20ca786',legacy='draftlatch_single104_20261229_2330',controller_sha=sha(HERE/'controller104.py'))
    public={'timings.csv':tab(new),'protocol.json':meta,'telemetry.json':tel,'cross_run.csv':tab(drift),
      'REPORT.zh.md':render(tables,drift,tel).encode(),'table2.tex':latex(tables['table2']).encode()}
    for k,v in tables.items():public[k+'.csv']=tab(v)
    for name in ['stats.py','verify.py','jobs.csv','data/reuse.csv','data/reference.csv']:
        public[Path(name).name]=(HERE/name).read_bytes()
    target=root/'share';target.mkdir(exist_ok=True)
    for name,b in public.items():write(target/name,b)
    write(target/'SHA256SUMS',''.join(sha(target/name)+'  '+name+'\n' for name in sorted(public)).encode())
    verify.verify(target)
    path=root/'DL1536_Results.zip'
    import io
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted([*public,'SHA256SUMS']):
            info=zipfile.ZipInfo('DL1536_Results/'+name);info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,(target/name).read_bytes())
    write(path,buf.getvalue())
    write(path.with_suffix('.zip.sha256'),(sha(path)+'  '+path.name+'\n').encode())
    write(root/'ANALYZED.json',dict(sha256=sha(path),formal=1536,verified=True))
    print(target/'REPORT.zh.md',path,flush=True)
