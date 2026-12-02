import pickle,numpy as np,pandas as pd,itertools
exec(open('cv.py').read().split("res=[")[0])
R,PRED=pickle.load(open('cv_res.pkl','rb'))
top=R[R.model!='-'].head(25)
keys=[(f,m) for f,m in zip(top.feats,top.model)]
def sc(ks): return emd(Y,mono(np.mean([PRED[k] for k in ks],0))).mean()
best=[]
for r in [2,3,4,5]:
    for c in itertools.combinations(keys[:14],r): best.append((sc(c),c))
best.sort(key=lambda x:x[0])
for s,c in best[:10]: print(round(s,2),c)
# greedy forward
sel=[keys[0]]
while True:
    cand=[(sc(sel+[k]),k) for k in keys]; s,k=min(cand)
    if s>=sc(sel)-0.05: break
    sel.append(k)
print('greedy',round(sc(sel),2),sel)
P=mono(np.mean([PRED[k] for k in sel],0)); e=emd(Y,P)
print(pd.DataFrame({'sid':sids,'emd':e.round(1),'true_063':Y[:,3],'pred_063':P[:,3].round(1),'true_2':Y[:,6],'pred_2':P[:,6].round(1)}).to_string())
