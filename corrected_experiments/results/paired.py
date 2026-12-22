import numpy as np, csv, json, sys
from sklearn.metrics import cohen_kappa_score
rows=[r for r in csv.DictReader(open('split.csv')) if r['split']=='test']
y=np.array([int(r['kl']) for r in rows]); pid=np.array([r['patient'] for r in rows])
M=['ResNet50','InceptionResNetV2','Xception','DenseNet201']
P={m:np.load(f'probs/{m}_test_probs.npy') for m in M}; P['Ensemble']=sum(P[m] for m in M)/4
pred={m:P[m].argmax(1) for m in P}
ups=np.unique(pid); idx={u:np.where(pid==u)[0] for u in ups}
rng=np.random.default_rng(42); B=2000
boots=[np.concatenate([idx[u] for u in rng.choice(ups,len(ups))]) for _ in range(B)]
def acc(m,i): return (pred[m][i]==y[i]).mean()
def qwk(m,i): return cohen_kappa_score(y[i],pred[m][i],weights='quadratic')
out={}
for a,b in [('DenseNet201','InceptionResNetV2'),('DenseNet201','Xception'),('DenseNet201','ResNet50'),('Ensemble','DenseNet201')]:
    for name,f in [('acc',acc),('qwk',qwk)]:
        d0=f(a,np.arange(len(y)))-f(b,np.arange(len(y)))
        ds=np.array([f(a,i)-f(b,i) for i in boots])
        lo,hi=np.percentile(ds,[2.5,97.5]); p=2*min((ds<=0).mean(),(ds>=0).mean())
        out[f'{a}-{b}-{name}']=dict(diff=round(d0,4),ci=[round(lo,4),round(hi,4)],p=round(min(p,1),4))
        print(a,b,name,out[f'{a}-{b}-{name}'])
json.dump(out,open('paired_differences.json','w'),indent=1)
