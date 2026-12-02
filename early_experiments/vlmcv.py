exec(open('fine3.py').read().split("for k in")[0])
V=pd.DataFrame(pickle.load(open('out_soil-grain-vlm/vlm.pkl','rb')))
print('parsed',V.vals.notna().sum(),'/',len(V))
def cum(v):
    v=np.clip(np.array(v,float),0,None); v=v/max(v.sum(),1e-6)*100; return np.concatenate([np.cumsum(v)[:-1],[100]])  # cumulative at 11 supports
V=V[V.vals.notna()].copy(); V['cum']=V.vals.map(cum)
def vagg(ids,test):
    d=V[V.test==test]; out=[]
    for s in ids:
        x=d[d.sid==s]; out.append(np.stack(x.cum.values).mean(0) if len(x) else np.full(11,np.nan))
    return np.array(out)
VT=vagg(sids,False); VTe=vagg(tids,True)
print('raw VLM EMD on train:',emd(Y,mono(np.nan_to_num(VT,nan=50))).mean().round(2),' (mean-curve baseline ~85)')
print('corr per support (VLM vs truth):',[round(np.corrcoef(VT[:,j],Y[:,j])[0,1],2) for j in range(10)])
FE['vlm']=VT[:,:7]; FT['vlm']=VTe[:,:7]
FE['vlmr']=VT[:,:6]/np.maximum(VT[:,[6]],1); FT['vlmr']=VTe[:,:6]/np.maximum(VTe[:,[6]],1)
for cn,ks in {'vlm':['vlm'],'vlmr':['vlmr'],'vlm+hps':['vlm','hps'],'vlm+grad':['vlm','grad'],'vlmr+hps':['vlmr','hps'],'vlm+sam+grad':['vlm','sam','grad']}.items():
    Xf=np.column_stack([FE[k] for k in ks]); best=min((ev(Xf,m,t)[0],str(m),t) for m in [('ridge',3),('ridge',10),('ridge',30),('pls',1),('pls',2),('pls',3),('knn',3),('knn',5)] for t in ['ratio','logit'])
    print(cn,best)
pickle.dump((VT,VTe),open('vlm_agg.pkl','wb'))
