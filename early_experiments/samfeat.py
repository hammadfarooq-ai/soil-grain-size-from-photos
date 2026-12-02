exec(open('cv2s.py').read().split("if __name__")[0])
S=pd.DataFrame(pickle.load(open(os.environ.get('SAMPKL','out_sam/sam_grains.pkl'),'rb')))
TPS=4.5
def curves_img(r):
    g=r.grains; HW=r.H*r.W; out={}
    if len(g)==0:
        for k in ['sm_minor','sm_rect','sm_eqd','sm_minor_n','sm_eqd_n']: out[k]=np.zeros(len(SC))
        return out
    if os.environ.get('FILT','1')=='1':
        keep=~((g[:,5]>0)&(g[:,2]/np.maximum(g[:,1],1e-3)>4)); g=g[keep]
    area=g[:,0]; mino=g[:,1]/TPS; rect=g[:,3]/TPS; eqd=np.sqrt(4*area/np.pi)/TPS; cov=area.sum()
    for k,v in [('sm_minor',mino),('sm_rect',rect),('sm_eqd',eqd)]:
        out[k]=np.array([area[v>=d].sum()/HW for d in SC])
    out['sm_minor_n']=out['sm_minor']/max(cov/HW,1e-3); out['sm_eqd_n']=out['sm_eqd']/max(cov/HW,1e-3)
    return out
rows=[dict(sid=r.sid,test=r.test,cover=r.cover,ngr=len(r.grains),**curves_img(r)) for r in S.itertuples()]
SD=pd.DataFrame(rows); SCUR=['sm_minor','sm_rect','sm_eqd','sm_minor_n','sm_eqd_n']
def sagg(ids,test):
    d=SD[SD.test==test]; return {c:np.stack([np.stack(d[d.sid==s][c].values).mean(0) for s in ids]) for c in SCUR}
A.update(sagg(sids,False)); AT.update(sagg(tids,True))
