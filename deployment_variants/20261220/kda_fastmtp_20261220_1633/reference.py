"""Scoped compatibility with newer HF packages. No writes to the model directory."""
import verified
import torch,transformers,runpy,sys
from transformers.utils import import_utils
from transformers import modeling_rope_utils as rope
if not hasattr(import_utils,'is_torch_fx_available'):
    import_utils.is_torch_fx_available=lambda:hasattr(torch,"fx")
if 'default' not in rope.ROPE_INIT_FUNCTIONS:
    def default(cfg,device=None,**kw):
        assert cfg.head_dim==64 and cfg.partial_rotary_factor==1
        return 1./(6000000.**(torch.arange(0,64,2,device=device,dtype=torch.float32)/64)),1.
    rope.ROPE_INIT_FUNCTIONS['default']=default
from transformers import AutoConfig
from pathlib import Path
import json
original=AutoConfig.from_pretrained
def checked(root,*a,**kw):
    c=original(root,*a,**kw)
    config=json.loads((Path(root)/"config.json").read_bytes())
    assert config['rope_scaling'] is None and config['rope_theta']==6000000
    print("restoring original config.rope_scaling=None",c.rope_scaling)
    if c.rope_scaling is not None:
        assert c.rope_scaling.get("rope_type","default")=="default"
        type(c).rope_scaling=property(lambda self:None)
    return c
AutoConfig.from_pretrained=checked
runpy.run_path('Ling_KDA_FastMTP/check_reference.py',run_name='__main__')
