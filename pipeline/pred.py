import sys; sys.path.insert(0,'v2')
from model import *
def predict(E,F,alpha,downs=(2.5,),wfun=default_w,lkmin=-7,lkmax=6,rungs=None):
    tm=train_mask(E); m=fit_heads(E,F,np.where(tm)[0],alpha,rowweights(E)); P=[]
    for s in TIDS:
        i=np.where(E.test.values&(E.sid.values==s)&E.down.isin(downs).values&(True if rungs is None else E.rung.isin(rungs).values))[0]
        P.append(assemble(E.ppm.values[i],pred_heads(m,F[i]),wfun,lkmin,lkmax))
    return mono(np.stack(P))
def show(P,title=''):
    print(title); print(pd.DataFrame(P.round(0).astype(int),index=[t[4:22] for t in TIDS],columns=COLS).to_string())
if __name__=='__main__':
    E,F=load('px1.pkl',1,[0,1],128)
    for dn in [(2.5,),(1.0,),(4.0,)]:
        show(predict(E,F,1.0,dn),f'DINO heads down={dn}')
    show(pd.read_csv('submission_v13a.csv').iloc[:,1:].values,'old v13a')
