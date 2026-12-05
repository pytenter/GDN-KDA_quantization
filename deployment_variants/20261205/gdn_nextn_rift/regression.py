"""Independent dense Eq. (2) check, head-specific ranks and a partly filled block."""
import torch
from ranking import select_blocks,top_blocks

def run():
    torch.manual_seed(17)
    n=4471
    q=torch.randn(64,4,16)
    k=torch.randn(n,2,16)
    slots=torch.randperm(n)
    pos=torch.arange(n-64,n)
    picked=select_blocks(q,k,slots,n,pos,.25,tile=311)
    expected=[]
    for h in range(2):
        dense=torch.einsum("qgd,nd->qgn",q[:,h*2:h*2+2].double(),k[slots,h].double())*.25
        dense.masked_fill_(torch.arange(n)[None,None,:]>pos[:,None,None],-float("inf"))
        scores=dense.softmax(-1).sum((0,1))[:n-2048]/2
        blocks=[(i,scores[i:i+128].mean().item()) for i in range(0,n-2048,128)]
        ordered=sorted(blocks,key=lambda x:(-x[1],x[0]))
        result=[j for i,_ in ordered for j in range(i,min(i+128,n-2048))][:2048]
        expected.append(sorted(result))
    assert picked.tolist()==expected and expected[0]!=expected[1]
    assert top_blocks(torch.zeros(1,2049)).tolist()==[list(range(2048))]
    from qwen_hooks import row_penalties
    seen=torch.tensor([False,True,False,False,False])
    assert row_penalties(seen,torch.tensor([2,2,3,0])).tolist()==[
        [False,True,True,False,False],[False,True,True,False,False],
        [False,True,True,True,False],[True,True,True,True,False]]
    print("PASS: tiled RIFT Eq. (2), separate KV heads, partial blocks, ties and per-row generated-only presence")

if __name__=="__main__": run()
