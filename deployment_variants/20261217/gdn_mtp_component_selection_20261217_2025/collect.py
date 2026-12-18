from collect_build import *
d=B/sys.argv[1]
collect(d)
shutil.copyfile(N/'collect.sh',d/'go.sh')
seal(d)
