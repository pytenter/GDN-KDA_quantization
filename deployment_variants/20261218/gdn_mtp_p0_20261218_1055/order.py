import sys
def sequence(d):
 for rep in [0,1]:
  for b in range(4):
   for m in ('ax' if (b+d)%2==0 else 'xa'):yield f'{m}{rep}b{b}'
if __name__=='__main__':print(*sequence(int(sys.argv[1])))
