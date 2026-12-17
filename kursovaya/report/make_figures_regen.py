import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R="../results/"; O="figures/"
a=pd.read_csv(R+"ablation.csv")
fig,ax=plt.subplots(figsize=(9,4.2))
x=np.arange(len(a)); m=a.test_acc_mean.values; s=a.test_acc_std.values
ax.bar(x,m,color="#4C72B0",yerr=s,capsize=4,error_kw=dict(lw=1.2))
for i in range(len(a)): ax.text(i,m[i]+s[i]+0.0004,f"{m[i]:.4f}".replace(".",","),ha="center",fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(a.model,rotation=25,ha="right")
ax.set_ylim(0.965,0.9935); ax.set_ylabel("Точность на тестовой выборке")
ax.grid(axis="y",alpha=.3); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig(O+"fig_ablation.png",dpi=170); plt.close()

h=pd.read_csv(R+"hyper.csv")
fig,ax=plt.subplots(figsize=(9,4.6))
x=np.arange(len(h)); m=h.val_acc_mean.values; s=h.val_acc_std.values
ax.bar(x,m,color="#4C72B0",yerr=s,capsize=4,error_kw=dict(lw=1.2))
for i in range(len(h)): ax.text(i,m[i]+s[i]+0.0002,f"{m[i]:.4f}".replace(".",","),ha="center",fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(h.config,rotation=35,ha="right",fontsize=8)
ax.set_ylim(0.979,0.9915); ax.set_ylabel("Точность на валидационной выборке")
ax.grid(axis="y",alpha=.3); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig(O+"fig_hyper.png",dpi=170); plt.close()

g=pd.read_csv(R+"aug.csv")
conds=[c.split("|")[0] for c in g.columns if c.endswith("|mean")]
labels={(r.model,r.aug):("LeNet-S" if r.model=="lenet_s" else "LeNet-5")+(" + аугментация" if r.aug else "") for r in g.itertuples()}
fig,ax=plt.subplots(figsize=(10,4.8))
w=0.2; cols=["#1f77b4","#ff7f0e","#2ca02c","#d62728"]
for k,(i,r) in enumerate(g.iterrows()):
    mm=[r[c+"|mean"] for c in conds]; ss=[r[c+"|std"] for c in conds]
    ax.bar(np.arange(len(conds))+(k-1.5)*w,mm,w,yerr=ss,capsize=2,color=cols[k],label=labels[(r.model,r.aug)],error_kw=dict(lw=.8))
ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds,fontsize=9)
ax.set_ylim(0.6,1.0); ax.set_ylabel("Точность на тестовой выборке")
ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.12),ncol=4,frameon=False,fontsize=9)
ax.grid(axis="y",alpha=.3); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig(O+"fig_aug.png",dpi=170); plt.close()
