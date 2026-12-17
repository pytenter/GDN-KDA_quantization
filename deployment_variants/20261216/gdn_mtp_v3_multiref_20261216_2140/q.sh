for d in 0 1;do (bash run.sh "$d" qualify 0 >q$d.log 2>&1; echo $? > q$d.rc)& done
wait
