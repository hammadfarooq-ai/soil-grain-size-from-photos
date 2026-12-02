import pickle,numpy as np,pandas as pd
exec(open('cv.py').read().split("res=[")[0])
dfa=pd.DataFrame(ROWS); dte=dfa[dfa.test].reset_index(drop=True)
ss=pd.read_csv('data/sample_submission.csv'); tids=ss.sample_id.values
def mats(keys):
    Mi=imgmat(keys); Xs=sampmat(Mi)
    Mt=np.hstack([np.stack(dte[k].values) for k in keys]); Xt=np.stack([Mt[dte.sid.values==s].mean(0) for s in tids])
    return Mi,Xs,Mt,Xt
ENS=[('ps','knn3'),('gr','knn3'),('ps','pls3'),('hand','pls3'),('dino1','pls1')]
preds=[]
for fs,mn in ENS:
    Mi,Xs,Mt,Xt=mats(FS[fs]); fn=MODELS[mn.replace('_img','')]
    if mn.endswith('_img'):
        ys=np.stack([Y[list(sids).index(s)] for s in df.sid]); p=np.stack([fn(Mi,ys,Mt[dte.sid.values==s]).mean(0) for s in tids])
    else: p=fn(Xs,Y,Xt)
    preds.append(p)
    if fs in('ps','gr'):
        sc=StandardScaler().fit(Xs); z=np.abs(sc.transform(Xt)).max(1); print(fs,'max|z| per test:',dict(zip([t[4:18] for t in tids],z.round(1))))
P=mono(np.mean(preds,0))
out=pd.DataFrame(P.round(2),columns=COLS); out.insert(0,'sample_id',tids); print(out.to_string())
out.to_csv('submission_v1.csv',index=False)
