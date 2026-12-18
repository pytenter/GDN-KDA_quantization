from collect_build import patch
def stream(f):
 patch(f,'    start=perf_counter()\n    first=None','    milestones={}\n    pending=[4096,2048,1024,256]\n    start=perf_counter()\n    first=None')
 patch(f,'            n0=meta["completion_tokens"]','''            n0=meta["completion_tokens"]
        if pending and meta["completion_tokens"]>=pending[-1]:
            milestones[str(pending.pop())]=(meta["completion_tokens"],perf_counter())''')
 patch(f,'    return dict(start=start,first_packet=first,','    return dict(milestones=milestones,start=start,first_packet=first,')
 patch(f,'input_tokens=len(ids),torch_allocator=info.get("allocator")','input_tokens=len(ids),torch_allocator=info.get("allocator"),graph_histogram=info["batch_histogram"]')
