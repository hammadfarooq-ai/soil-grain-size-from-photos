exec(open('v8.py').read().split("# test")[0])
def Fd(y,d): return np.interp(np.log10(d),np.log10(X),y)
E1=pd.DataFrame(pickle.load(open('out_eqdino/eqdino.pkl','rb'))); E1['K']=32; E1['src']='B'
E2=pd.DataFrame(pickle.load(open('out_eqdino2/eqdino2.pkl','rb'))); E2['src']='L'
E=pd.concat([E1,E2],ignore_index=True); DG=sorted(E1.d.unique())
def fm(src,K,ids,test):
    e0=E[(E.src==src)&(E.K==K)&(E.test==test)]; return {d:np.stack([np.stack(e0[(e0.d==d)&(e0.sid==s)].f.values).astype(np.float32).mean(0) for s in ids]) for d in DG}
SETS={'B32':('B',32),'L24':('L',24),'L40':('L',40)}
FR={k:fm(*v,sids,False) for k,v in SETS.items()}; FTt={k:fm(*v,tids,True) for k,v in SETS.items()}
def model(F,idx,alpha):
    Xs=np.vstack([F[d][idx] for d in DG]); ys=np.concatenate([logit(np.array([Fd(Y[i],d) for i in idx])) for d in DG])
    sc=StandardScaler().fit(Xs); m=Ridge(alpha=alpha).fit(sc.transform(Xs),ys)
    return lambda G,j: np.array([[np.interp(np.log(s),np.log(DG),row) for s in [2,6.3,20]] for row in np.array([sig(m.predict(sc.transform(G[d][j]))) for d in DG]).T])
L={}
for k in SETS:
    for alpha in [300,1000,3000]:
        P=np.zeros((n,3))
        for i in range(n):
            idx=np.where(np.arange(n)!=i)[0]; P[i]=model(FR[k],idx,alpha)(FR[k],[i])[0]
        L[(k,alpha)]=P; print(k,alpha,'MAE 2/6.3/20',np.abs(P-Y[:,6:9]).mean(0).round(2),np.abs(P-Y[:,6:9]).mean().round(2))
rv7=ev(np.column_stack([FE['color'],FE['sc1']]),('ridge',10),'ratio')[1]
def assemble(C):
    P=np.zeros((n,11)); P[:,10]=100; P[:,6:9]=C; P[:,9]=Pc[:,9]; P[:,:6]=np.clip(rv7,0,1.05)*P[:,[6]]; return mono(P)
best={k:min([a for a in [300,1000,3000]],key=lambda a:np.abs(L[(k,a)]-Y[:,6:9]).mean()) for k in SETS}; print('best alpha',best)
for combo in [['B32'],['L24'],['L40'],['B32','L24','L40'],['L24','L40']]:
    Ceq=np.mean([L[(k,best[k])] for k in combo],0)
    for w in [0.5,0.75]: print(combo,'w_eq',w,'LOO EMD',emd(Y,assemble(w*Ceq+(1-w)*Pc[:,6:9])).mean().round(2))
T={k:model(FR[k],np.arange(n),best[k])(FTt[k],np.arange(len(tids))) for k in SETS}
pickle.dump((T,best),open('eq2_test.pkl','wb'))
