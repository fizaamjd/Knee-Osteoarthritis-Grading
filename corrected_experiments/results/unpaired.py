import numpy as np, pandas as pd, json
from sklearn.model_selection import train_test_split
from sklearn.metrics import cohen_kappa_score, balanced_accuracy_score
df=pd.read_csv('split.csv'); SEED=42
ntest=(df.split=='test').sum(); nval=(df.split=='val').sum()
r_i,te_i=train_test_split(np.arange(len(df)),test_size=ntest,stratify=df.kl,random_state=SEED)
I=df.iloc[te_i].reset_index(drop=True); pI=np.load('probs/Xception_imagesplit_test_probs.npy').argmax(1)
print('image-split acc check', (pI==I.kl.values).mean().round(4))
P=df[df.split=='test'].reset_index(drop=True); pP=np.load('probs/Xception_test_probs.npy').argmax(1)
rng=np.random.default_rng(42); B=2000
def boot(D,pred):
    ups=D.patient.unique(); g={u:np.where(D.patient.values==u)[0] for u in ups}
    out=[]
    for _ in range(B):
        i=np.concatenate([g[u] for u in rng.choice(ups,len(ups))]); y=D.kl.values[i]; p=pred[i]
        out.append(((p==y).mean(), balanced_accuracy_score(y,p), cohen_kappa_score(y,p,weights='quadratic')))
    return np.array(out)
bI=boot(I,pI); bP=boot(P,pP)
base=lambda D,p:np.array([(p==D.kl.values).mean(),balanced_accuracy_score(D.kl.values,p),cohen_kappa_score(D.kl.values,p,weights='quadratic')])
d0=base(I,pI)-base(P,pP); d=bI-bP
res={}
for k,n in enumerate(['acc','bal','qwk']):
    lo,hi=np.percentile(d[:,k],[2.5,97.5]); p=2*min((d[:,k]<=0).mean(),(d[:,k]>=0).mean())
    res[n]=dict(diff=round(float(d0[k]),4),ci=[round(lo,4),round(hi,4)],p=round(min(p,1),4)); print(n,res[n])
json.dump(res,open('imagesplit_vs_participant_diff.json','w'),indent=1)
