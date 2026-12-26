"""Hibana §3.3.1, Eq. 2 for a serial native MTP head, B=1.
EMA of the per-round tested-position ratio. Initialization and EMA weight
are preset reproduction choices, not claims about the original engine.
"""
def depth(q,c):
    assert 0 <= q <= 1 and 0 < c < 1
    best,value=1,1+q
    term,total=q,1+q
    for d in range(2,16):
        term*=q
        total+=term
        v=total/(1+c*(d-1))
        if v>value+1e-12:
            best,value=d,v
    return best

class HibanaFeedback:
    def __init__(self):
        self.q=.75
        self.t=0
        self.last=None
    def observe(self,k,a):
        assert 0<=a<=k<=15 and k>=1
        n=a+int(a<k)
        self.q=.8*self.q+.2*a/n
        self.t+=1
        self.last=[int(k),int(a),int(n)]
