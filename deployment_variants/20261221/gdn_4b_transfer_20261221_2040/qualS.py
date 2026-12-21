from jobs4 import *
i=int(sys.argv[1]);key=screen(i)[0 if i==0 else 3]
go(sys.argv[2],i,'p1check',96,[(key,m) for m in ['fixed1','fixed3','fixed5','fixed15','linear11']])
