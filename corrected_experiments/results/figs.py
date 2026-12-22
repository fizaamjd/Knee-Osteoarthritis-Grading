import numpy as np, pandas as pd, matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times","STIXGeneral"],"mathtext.fontset":"stix",
 "font.size":7,"axes.titlesize":7.5,"axes.labelsize":7,"xtick.labelsize":6.5,"ytick.labelsize":6.5,"legend.fontsize":6,
 "pdf.fonttype":42,"axes.linewidth":0.5,"xtick.major.width":0.5,"ytick.major.width":0.5})
df=pd.read_csv("split.csv"); y=df[df.split=="test"].kl.values
M=["ResNet50","InceptionResNetV2","Xception","DenseNet201"]; T={"ResNet50":"ResNet-50","InceptionResNetV2":"InceptionResNetV2","Xception":"Xception","DenseNet201":"DenseNet-201"}
P={m:np.load(f"probs/{m}_test_probs.npy") for m in M}; P["Ensemble"]=sum(P[m] for m in M)/4; T["Ensemble"]="Ensemble"
K=list(P); G=[f"KL{i}" for i in range(5)]
import os; out=os.environ.get("FIG_DIR", ".") + "/"
fig,ax=plt.subplots(1,5,figsize=(7.16,1.72),constrained_layout=True)
for a,m in zip(ax,K):
    c=confusion_matrix(y,P[m].argmax(1),labels=range(5)); r=c/c.sum(1,keepdims=True)
    a.imshow(r,cmap="Blues",vmin=0,vmax=1)
    for i in range(5):
        for j in range(5): a.text(j,i,c[i,j],ha="center",va="center",fontsize=6,color="white" if r[i,j]>0.55 else "black")
    a.set_xticks(range(5),G,rotation=0); a.set_yticks(range(5),G if a is ax[0] else [""]*5)
    a.set_title(T[m]); a.set_xlabel("Predicted grade"); a.tick_params(length=0)
    for s in a.spines.values(): s.set_visible(False)
ax[0].set_ylabel("Reference grade")
fig.savefig(out+"fig_confusion.pdf")
col=["#0072B2","#E69F00","#009E73","#D55E00","#CC79A7"]; ls=["-","--","-.",":","-"]
fig,ax=plt.subplots(1,5,figsize=(7.16,1.85),constrained_layout=True,sharey=True)
for a,m in zip(ax,K):
    for k in range(5):
        f,t,_=roc_curve(y==k,P[m][:,k]); a.plot(f,t,color=col[k],ls=ls[k],lw=0.9,label=f"{G[k]} ({auc(f,t):.2f})")
    a.plot([0,1],[0,1],color="0.6",lw=0.5,ls=":"); a.set_title(T[m]); a.set_xlabel("False positive rate")
    a.set_xlim(0,1); a.set_ylim(0,1.01); a.set_xticks([0,0.5,1],["0","0.5","1"]); a.set_yticks([0,0.5,1],["0","0.5","1"]); a.set_aspect("equal"); a.legend(loc="lower right",frameon=False,handlelength=1.6,borderaxespad=0.2,labelspacing=0.2)
ax[0].set_ylabel("True positive rate")
fig.savefig(out+"fig_roc.pdf")
