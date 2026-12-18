import os
d=set(os.listdir('results/v3_done'))
from collections import Counter
c=Counter();m=Counter()
for l in open('jobs_v3.txt'):
    f=l.split()
    if len(f)<6 or f[0][0]!='P': continue
    k=f"{f[1]}_{f[2]}_Z{f[3]}_p{f[4]}_r{f[5]}"
    c[f[0]]+=1
    if any(x==k or x.startswith(k+'_') for x in d): m[f[0]]+=1
print({p:f"{m[p]}/{c[p]}" for p in sorted(c)})
