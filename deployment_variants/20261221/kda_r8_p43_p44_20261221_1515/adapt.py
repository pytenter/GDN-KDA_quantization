"""Construct the variable-depth runtime from the verified P4 stage, never patch a shared checkout."""
from lib4 import *
from kda_r8_one_read import OLD as RUN, SHA
OLD_RUN=D.parent/RUN

def adapt(dst):
 def change(file,old,new):
  p=dst/file;v=p.read_text();assert v.count(old)==1,(file,old)
  p.write_text(v.replace(old,new))
 def block(f,a,b,new):
  v=(dst/f).read_text()
  change(f,v[v.index(a):v.index(b,v.index(a))],new)
 for n in 'lib4 math4 reference execute4 evaluate4 cost4 kda_r8_one_read device43'.split():shutil.copyfile(D/(n+'.py'),dst/(n+'.py'))
 f='controller.py'
 change(f,'from actions import act','from actions import act\nimport device43')
 change(f,"  self.models=self.variants['C0']","  self.variants={'C3':self.variants['C3']}\n  self.models=self.variants['C3']")
 change(f,"self.choose(next(iter(self.meta)),'C0')","self.choose(next(iter(self.meta)),'C3')")
 change(f,'  self.train_key=key','  self.kind=None;self.charges=None;self.train_key=key')
 change(f,' def decide(self,cap,flag,m,probe=None):',"""  if label in ('Q23',*device43.STEPS):
   device43.bind(self,key,label);self.keep=True
 def decide(self,cap,flag,m,probe=None):""")
 change(f,'  if self.preset is not None:',"""  if self.kind is not None and (self.preset is None or self.charges is not None):
   k=device43.drive(self)
  elif self.preset is not None:""")
 change(f,'  self.graph={};self.events={}',"""  old=s.stage
  def stage(left,right):
   if left==right:return
   assert left==self.cur.get('staged',1) and right==left+1<=15
   self.cur['staged']=right
   return old(left,right)
  s.stage=stage
  self.graph={};self.events={}""")
 f='worker.py'
 change(f,'  online.init(self)','  online.init(self)\n  import device43\n  device43.init(online,states)')
 change(f,"  result=verify(self,b,*a,**kw)",'''  if control.get('cal'):
   seg=online.seg
   assert w==16 and torch.equal(seg.tokens.flatten(),info.draft_token.flatten()[1:])
   current['candidate']=info.draft_token.flatten().tolist()
   current['prob']=seg.logits.float().softmax(-1).amax(-1).tolist()
  if control.get('ev'):control['ev'][1].record()
  result=verify(self,b,*a,**kw)
  if control.get('ev'):control['ev'][2].record()
  if control.get('cal'):current['pred']=result.logits_output.next_token_logits.argmax(-1).flatten().tolist()''')
 change(f,"   result.p2=dict(current,graph=id(g),rows=g.raw_num_token)",'''   assert current['target_launch']==k+1
   if online.code:assert current.get('staged',1)==k
   if control.get('ev'):control['ev'][3].record()
   result.p2=dict(current,graph=id(g),rows=g.raw_num_token)''')
 change(f,"  if label in online.variants:",'''  control['cal']=label=='warmseg' and tag=='c15'
  if online.kind is not None:
   assert online.keep and online.bound[0]==key
   online.arm('Q')
  elif label in online.variants:''')
 change(f,"bound=online.bound if online.code=='C' else None","package=online.fingerprint,bound=online.bound if online.code=='C' or online.kind else None")
 for p in dst.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
