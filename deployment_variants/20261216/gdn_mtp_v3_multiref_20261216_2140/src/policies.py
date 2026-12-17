"""Causal histories and untrained adaptive-depth baselines."""

from collections import deque
from math import sqrt
from statistics import mean, variance


DEPTHS = (3,4,5,6,7)
ALPHA = .2


class History:
    def __init__(self,q=.75):
        self.recent = deque(maxlen=16)
        self.q = q
        self.curve = None
        self.success = [0]*7
        self.tested = [0]*7
        self.proposed = [0]*7
        self.total = self.full_run = self.reject_run = 0

    def observe(self,k,a,n):
        assert 0<=a<=k<=7
        observed = min(k,a+1)
        self.q = (1-ALPHA)*self.q+ALPHA*a/observed
        adjusted = a+int(a==k and k<7)
        self.curve = adjusted if self.curve is None else .5*self.curve+.5*adjusted
        self.total += 1
        self.full_run = self.full_run+1 if a==k else 0
        self.reject_run = self.reject_run+1 if a<k else 0
        self.recent.append((k,a,n,observed))
        for i in range(7):
            self.success[i] += i<a
            self.tested[i] += i<observed
            self.proposed[i] += i<k

    def features(self):
        last = self.recent[-1] if self.recent else (0,0,0,0)
        k,a,n,_ = last
        vals = [k,a,n,a+1 if a<k else 0,self.q,self.full_run,self.reject_run]
        for w in (4,8,16):
            past = list(self.recent)[-w:]
            lengths = [r[1] for r in past]
            vals.extend((mean(lengths) if lengths else 0,
                         sum(lengths)/max(1,sum(r[3] for r in past)),
                         variance(lengths) if len(lengths)>1 else 0,len(past)))
        for a,r,p in zip(self.success,self.tested,self.proposed):
            vals.extend((a/r if r else float("nan"),r,p-r,self.total-p))
        return vals


def h_targets(q):
    return [sum(q**j for j in range(k+1)) for k in DEPTHS]


def best_rate(gain,cost):
    return DEPTHS[max(range(len(DEPTHS)),key=lambda i:(gain[i]/cost[i],-i))]


def hibana(q,c):
    return best_rate(h_targets(q),[1+c*(k-1) for k in DEPTHS])


def curvek(depth,cost):
    return 7 if depth is None else best_rate([1+min(k,depth) for k in DEPTHS],cost)


def survival(success,tested,prior,cost,strength=12):
    total = 1.0
    value = 1.0
    emitted = []
    for j in range(7):
        total *= (success[j]+prior[j]*strength)/(tested[j]+strength)
        value += total
        if j+1 in DEPTHS:
            emitted.append(value)
    return best_rate(emitted,cost)


def svip(entropies,h):
    for k in DEPTHS[:-1]:
        if sqrt(max(0,entropies[k-1])) > h:
            return k
    return DEPTHS[-1]
