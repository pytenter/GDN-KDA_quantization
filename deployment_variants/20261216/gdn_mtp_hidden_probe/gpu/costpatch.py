from pathlib import Path
src=Path('plain.py').read_text()
src=src.replace('    references = []','''    from shadow import Shadow
    agent=Shadow(out,root)
    paired_deep.before=agent.callback
    references = []''')
i=src.index('        nonlocal seed_output');j=src.index('    @wraps(sample)',i)
src=src[:i]+'''        return agent.forward(mtp,self,ids,pos,frame,attention.WIDTH,args,kwargs)

'''+src[j:]
i=src.index('                # Read the vocabulary');j=src.index('        active=key,position',i)
src=src[:i]+'''                receipt=agent.run(branch,self,batch,snap,spec['prefix_sha256'])
                receipt['position']=position;traces[key].append(receipt)
                control['apply'](self,3);snap.restore();snap.check()
                pool.mamba_pool.replayssm_is_flush[slot].fill_(int(flush))
'''+src[j:]
src=src.replace('seeds[key]=seed_output[n-1:n].clone()', 'agent.remember(n)')
src=src.replace('import paired_deep','import paired_shadow as paired_deep')
Path('cost_probe.py').write_text(src)
s=Path('paired_deep.py').read_text().replace('        active["candidates"] = info.draft_token','        before()\n        active["candidates"] = info.draft_token')
Path('paired_shadow.py').write_text(s)
