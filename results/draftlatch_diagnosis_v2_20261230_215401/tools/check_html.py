import sys,json
from pathlib import Path
f=Path(sys.argv[1]).read_text()
s=f.split('<script>',1)[1].split('</script>')[0]
pre="""const elements={};const document={getElementById:k=>elements[k],createElementNS:(ns,t)=>({setAttribute:()=>0})};
let Option=function(i,v){this.value=v};
for(let k of 'case mode viz tip idx next prev count zoom numbers'.split(' ')){
 elements[k]={value:'2',options:[{}],add:v=>null,setAttribute:()=>0,appendChild:()=>0}}
elements.case.value=Object.keys(JSON.parse(String.raw`@@KEYS@@`))[0];elements.mode.value='four';elements.zoom.value='1';
"""
v=json.loads(s.split('const data=',1)[1].split(';\nconst el=',1)[0])
print(pre.replace('@@KEYS@@',json.dumps({k:1 for k in v})));print(s)
print("""for (const key in data){elements.case.value=key; for(const mode of ['four','AR','A','SVIP','Step']){elements.mode.value=mode;change();for(const i of [1,5,1e6]){elements.idx.value=i;draw();if(/NaN/.test(elements.numbers.innerHTML)) throw Error(key)}}} console.log('passed view checks',Object.keys(data).length)""")
