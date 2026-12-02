import sys; sys.path.insert(0,'v2')
from model import *
from sklearn.linear_model import LogisticRegression
FINE=[s for s in SIDS if YD[s][3]>=30]+['H616']; GRV=[s for s in SIDS if s not in FINE]
def run(zoom,blocks,npc,Cc,rungs_tr=(0,1,2,3)):
    E,F=load('px1.pkl',zoom,blocks,npc); tm=train_mask(E)&E.rung.isin(rungs_tr).values; yrow=np.array([0 if s in FINE else 1 for s in E.sid.values]) if True else None
    def fit(idx): 
        sc=StandardScaler().fit(F[idx]); return sc,LogisticRegression(C=Cc,max_iter=2000).fit(sc.transform(F[idx]),[0 if s in FINE else 1 for s in E.sid.values[idx]])
    def pr(m,i): return m[1].predict_proba(m[0].transform(F[i]))[:,1]
    res={}
    for nm,ctr,cte in [('all',None,None),('M->S','Motorola Edge','Samsung A52'),('S->M','Samsung A52','Motorola Edge')]:
        p={}
        for st in set(SITE.values()):
            hold=[s for s in SIDS if SITE[s]==st]; inh=E.sid.isin(hold).values
            m=fit(np.where(tm&~inh&(True if ctr is None else E.cam.values==ctr))[0])
            for s in hold:
                i=np.where(tm&(E.sid.values==s)&(True if cte is None else E.cam.values==cte))[0]
                if len(i): p[s]=pr(m,i).mean()
        acc=np.mean([(p[s]>0.5)==(s in GRV) for s in p]); res[nm]=(acc,p)
    m=fit(np.where(tm)[0]); return res,m,E,F,pr
if __name__=='__main__':
    for zoom,blocks,npc,Cc in [(1,[0,1],64,0.1),(2,[0,1],64,0.1),(1,[0,1],None,0.01),(1,[3],64,0.1),(2,[1,2],64,0.1)]:
        res,m,E,F,pr=run(zoom,blocks,npc,Cc); print(zoom,blocks,npc,Cc,{k:round(v[0],2) for k,v in res.items()}, 'wrong:',[ (s,round(v,2)) for s,v in res['all'][1].items() if (v>0.5)!=(s in GRV)])
        for s in TIDS:
            out=[]
            for dn in [2.5,1.0,4.0]:
                out.append([round(float(pr(m,np.where(E.test.values&(E.sid.values==s)&(E.down.values==dn)&(E.rung.values==r))[0]).mean()),2) for r in [0,2,4]])
            print(f'   {s[4:22]:20s}',out)
