import unittest
from metrics import *
import ast

class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.s=books['speed8',0]
        self.a=np.zeros(15,int);self.a[1]=-2;self.a[3]=7
        self.b=np.arange(15)+1
        self.b[7]=11;self.b[11]=15
        self.t=np.zeros(15,bool)
    def pick(self,n):return run('B'+str(n),self.s,self.a,self.b,self.t,.00005)
    def test_boundary(self):
        p=self.pick(0)
        for L in range(16):
            c=ideal(self.s,p,L,max(1,L))
            self.assertEqual(c['A2'].k,min(7,L+1))
            self.assertEqual(c['A7'].k,c['A2'].k)
            self.assertEqual(c['A8'].k,min(15,L+1))
            self.assertEqual(c['A3'].k,max(L,7))
            self.assertEqual(c['A6'].k,1 if L==0 else 3 if L<3 else 7)
            self.assertEqual(c['A4-12'].k,L if L>=12 else 7)
            self.assertEqual(c['A5'].k,max(1,L) if L<=2 else 7)
        self.assertEqual(ideal(self.s,p,4,4)['A7'].checks,5)
        self.assertEqual(ideal(self.s,p,15,15)['A7'].checks,6)
        self.assertEqual(position([1,248046,3],3),2)
        self.assertEqual(position([248044],1),1)
    def test_decisions(self):
        self.assertEqual(self.pick(4).k,11);self.assertEqual(self.pick(5).k,15)
        self.assertEqual(self.pick(6).k,15)
        self.b[5]=5
        for j in (3,6):self.assertEqual(self.pick(j).k,5)
        self.assertEqual(self.pick(7).k,7)
        self.t[5]=True;self.assertEqual(self.pick(7).k,5)
        self.assertEqual(self.pick(7).monitors,1)
        self.a[3]=3
        for j in range(3,8):
            self.assertEqual(self.pick(j).visits,(1,3));self.assertEqual(self.pick(j).k,3)
    def test_causal(self):
        # Poison all unseen future representations after every legal decision.
        import predict3
        torch=legacy()
        x=A['x'][::89].copy()
        for m in range(1,15):
            xx=x.copy();xx[:,m:]=np.nan
            np.testing.assert_array_equal(signals(x)[:,:m],signals(xx)[:,:m])
            for fx in ('F1','F12'):
                apply=lambda a:predict3.features(torch.from_numpy(a[:,:m]),None,fx,None)
                assert torch.equal(apply(x),apply(xx))
        class Guard:
            def __init__(self,v,allowed):self.v=v;self.allowed=allowed
            def __getitem__(self,m):
                assert m in self.allowed,(m,self.allowed)
                return self.v[m]
        for i in range(0,len(A['L']),7):
            for method in Bs[3:]:
                p=use(i,method);m=p.first_lock
                a=Guard(D['action'][i],[v for v in p.visits if v<=m])
                b=Guard(D['best'][i],[v for v in p.visits if v>m])
                t=Guard(D['trigger'][i],range(m+1,min(p.original,p.k+1)) if method=='B7' else [])
                g=A['group'][i]
                self.assertEqual(run(method,books[g,A['fold'][i]],a,b,t,price[g]),p)
    def test_no_leakage(self):
        for f in range(4):
            train=(A['panel']=='V3')&(A['L']>=0)&(A['fold']!=f)
            test=A['fold']==f
            for k in ('prompt_id','input_hash','key','prefix'):
                self.assertFalse(set(A[k][train])&set(A[k][test]))
            for g in G:
                tr=train&(A['group']==g)
                s=books[g,f]
                self.assertAlmostEqual(s['rho'],(A['n'][tr].sum(0)/A['t'][tr].sum(0)).max())
                np.testing.assert_allclose(s['cost'],A['t'][tr].mean(0))
                np.testing.assert_allclose(np.load(Z/f'cache/{g}-{f}-trigger.npy'),np.quantile(signals(A['x'][tr]),.95,axis=0))
    def test_archived(self):
        assert not any(r['agree']!='True' for r in rows(Z/'path-audit.csv'))
        assert len(rows(Z/'path-audit.csv'))==2852*4+727*2
        assert len(rows(O/'P0-fold-check.csv'))==24
        # The original V2 charges are exactly the sum of the recorded observation gaps.
        import graph_costs
        fees={g:graph_costs.prices(read(PROBE/(g+'.json')))['fees'] for g in G}
        for r in rows(U/'analysis/p0-prefix.csv'):
            if r['method']=='fixed':continue
            gaps=ast.literal_eval(r['gaps'])
            price0=fees[r['group']]
            cost=sum(price0[v] for v in gaps)+price0[1 if r['method']=='v2' else 3]
            self.assertAlmostEqual(cost,float(r['predicted_cost_us'])*1.e-6,places=10)
    def test_integrity(self):
        for panel,g,I in groups():
            assert np.array_equal(A['n'][I],1+np.minimum(A['L'][I,None],np.arange(1,16)))
            for tag in ['table2','table3']:
                t=[r for r in rows(O/(tag+'.csv')) if r['panel']==panel and r['group']==g]
                self.assertEqual(sum(int(x['n']) for x in t),len(I))
                self.assertAlmostEqual(sum(float(x['loss_share_pct'] or 0) for x in t),100)
            for i in I:
                z=use(i)
                for name in Bs:
                    p=use(i,name)
                    assert 1<=p.k<=15 and p.k>=max(p.visits) and len(set(p.visits))==p.checks
                    if name=='B3' or name=='B7':assert p.k<=z.k
                    if name=='B4' or name=='B5':assert p.k>=z.k
                    if name=='B2':assert list(p.visits)==list(range(1,min(p.k,14)+1))
                    if name=='B1':assert list(p.visits)==list(range(1,p.visits[-1]+1))
                    assert p.checks+p.monitors<=14
                    if p.monitors==0:
                        s=books[g,A['fold'][i]]
                        self.assertAlmostEqual(sum(s['fee'][v] for v in np.diff([0,*p.visits])),p.fee)
        tests=[r for r in rows(O/'paired.csv') if r['family']=='main14']
        assert len(tests)==14
        assert all(float(r['p'])<=float(r['holm'])<=1 for r in tests)
        assert len(rows(O/'cost_curve.csv'))==4*8*11
        for r in rows(O/'table5.csv'):
            q=next(x for x in rows(O/'table4.csv') if x['panel']==r['panel'] and x['group']==r['group'] and x['method']==r['method'])
            self.assertAlmostEqual(float(q['total_N'])/(float(q['seconds'])+int(q['prefixes'])*1e-6*float(r['B0_us_round'])),float(q['tok_s'])/(1+float(q['vs_v3'])/100))
if __name__=='__main__':unittest.main(verbosity=2)
