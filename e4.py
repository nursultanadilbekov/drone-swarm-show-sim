import numpy as np, json
from planner import Show, N
import simulator as S
R=json.load(open('results.json'))
for k in [k for k in R if k.startswith('fault')]: del R[k]
ms=Show("minsnap"); SEEDS=list(range(101,121))
E4={}
for dl in [0.25,0.5,0.75,1.0]:
    for safety in [0,1]:
        allsep=[]
        for i in range(N):
            r=S.simulate(ms,[0.04]*20,[0.01]*20,SEEDS,fault=dict(kind='desync',drone=i,delay=dl),safety=bool(safety),comp=False)
            allsep+= r['minsep'].tolist()
        a=np.array(allsep)
        E4[f"{dl}_{safety}"]=dict(min=float(a.min()),mean=float(a.mean()),p05=float(np.percentile(a,5)),
            below_030=float((a<0.30).mean()),below_015=float((a<0.15).mean()),n=len(a))
        print(dl,safety,E4[f"{dl}_{safety}"])
for safety in [0,1]:
    r=S.simulate(ms,[0.04]*20,[0.01]*20,SEEDS,safety=bool(safety),comp=False)
    E4[f"nofault_{safety}"]=dict(rmse=float(r['rmse'].mean()),minsep=float(r['minsep'].min()),shape=float(r['shape_rmse'].mean()))
    print('nofault',safety,E4[f"nofault_{safety}"])
R['E4_desync']=E4
json.dump(R,open('results.json','w'),indent=1)
