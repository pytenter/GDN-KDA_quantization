"""Fixed prediction-only extraction and isolated full-program HumanEval tests."""
import json,re,os,subprocess,secrets,shutil,textwrap
from fractions import Fraction
from decimal import Decimal
def normnum(s):
    try:
        v=s.replace(',','').replace('−','-').strip()
        if len(v)>120:return None
        if '/' in v:
            a,b=v.split('/')
            return Fraction(Decimal(a))/Fraction(Decimal(b))
        return Fraction(Decimal(v))
    except (ArithmeticError,ValueError):
        return None
def gsm_extract(text):
    s=text.replace('−','-').replace('\\,','').replace('\\$','').replace('$','')
    s=re.sub(r'\\(?:d?frac)\{(-?\d+)\}\{(\d+)\}',r'\1/\2',s)
    # Choose the last explicit box or answer delimiter. Otherwise last numeric value.
    hit=list(re.finditer(r'\\boxed\s*\{([^{}]*)\}|####\s*([^\n]*)',s))
    line=(hit[-1].group(1) or hit[-1].group(2) or '') if hit else s
    found=re.findall(r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?|[+-]?\.\d+',line)
    num=normnum(found[-1]) if found else None
    return num,('unparsed' if num is None else 'explicit' if hit else 'last_number')
def gsm_score(text,problem):
    gold=normnum(problem['answer'].rsplit('#### ',1)[1])
    assert gold is not None
    pred,kind=gsm_extract(text)
    return int(pred==gold),kind
def program(text,r):
    m=re.search(r'```(?:python3?|py)?[ \t]*\r?\n(.*?)(?:```|\Z)',text,flags=re.S|re.I)
    code=(m.group(1) if m else text).strip('\n\r')
    # Primary protocol is complete Python code. No candidate repair, no resampling.
    if not code.strip():return ''
    return code+'\n\n'+r['test']+'\ncheck('+r['entry_point']+')\n'
# No model-written code is executed outside an isolated subprocess in a fresh container.
INNER="""import sys,os,signal,resource
source=sys.stdin.buffer.read()
resource.setrlimit(resource.RLIMIT_CPU,(4,5))
resource.setrlimit(resource.RLIMIT_FSIZE,(1048576,1048576))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_NOFILE,(64,64))
signal.alarm(6)
end=os._exit
try:
 exec(compile(source,'<submission>','exec'),{'__name__':'__candidate__'})
except SyntaxError:end(42)
except AssertionError:end(43)
except BaseException:end(44)
end(41)
"""
class Sandbox:
    def __init__(self,cli,image):
        assert cli in ('docker','podman') and shutil.which(cli),'No isolated scorer. Use another authorized CPU machine with Docker/Podman.'
        self.cli=cli
        self.image=subprocess.check_output([cli,'image','inspect','--format','{{.Id}}',image],text=True,timeout=30).strip()
        assert re.fullmatch(r'(sha256:)?[0-9a-f]{64}',self.image),self.image
        assert self.run('assert 1+1==2')=='passed' and self.run('assert False')=='failed'
    def run(self,source):
        if not source:return 'empty'
        name='gdn-eval-'+secrets.token_hex(10)
        cmd=[self.cli,'run','--rm','--name',name,'--pull=never','-i','--network=none',
         '--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--user=65534:65534',
         '--pids-limit=32','--memory=512m','--cpus=1','--tmpfs','/tmp:rw,noexec,nosuid,nodev,size=16m',
         '--workdir','/tmp','--entrypoint','python3',self.image,'-I','-B','-c',INNER]
        try:
            r=subprocess.run(cmd,input=source.encode(),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=25)
        except subprocess.TimeoutExpired:
            subprocess.run([self.cli,'rm','-f',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=15)
            raise RuntimeError('Container command timed out. Check runtime before resuming.')
        status={41:'passed',42:'syntax',43:'failed',44:'runtime',142:'timeout',152:'timeout'}
        if r.returncode not in status:
            raise RuntimeError('Unexpected container status '+str(r.returncode)+'; preserve cache and inspect instead of scoring as failure')
        return status[r.returncode]
