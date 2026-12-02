exec(open('cv2s.py').read().split("if __name__")[0])
CS={'all':CURVES,'bgall':['bg_0.0','bg_0.03','bg_0.06','bg_dark'],'bg+gg':['bg_0.03','bg_dark','gg_o','gg_c'],'abd+bg':['ab_0.0','ab_0.03','ad_0.0','ad_0.03','bg_0.0','bg_0.03','bg_0.06','bg_dark'],
    'noef':[c for c in CURVES if not c.startswith('ef')],'gg+ps':['gg_o','gg_c','ps_cum']}
cfgs=[(cn,a) for cn in CS for a in [1,3]]
LO={};TE={}
for cn,a in cfgs:
    e,P=loo(CS[cn],a,'ridge',10,False); LO[(cn,a)]=P; TE[(cn,a)]=full_pred(A,Y,AT,CS[cn],a,'ridge',10,False)[0]
    print(cn,a,'LOO',e.mean().round(2),'| Mue F(2,6.3,20):',TE[(cn,a)][2,6:9].round(0),'Test:',TE[(cn,a)][9,6:9].round(0))
Pl=mono(np.mean([LO[k] for k in cfgs],0)); Pt=mono(np.mean([TE[k] for k in cfgs],0))
print('ENSEMBLE LOO',emd(Y,Pl).mean().round(2))
v2=pd.read_csv('submission_v2_pooled.csv').iloc[:,1:].values
e=np.abs(Pt-v2); print('EMD(ens,v2) per test:',((e[:,1:]+e[:,:-1])/2*DL).sum(1).round(1))
out=pd.DataFrame(Pt.round(2),columns=COLS); out.insert(0,'sample_id',tids); out.to_csv('submission_v5_ens.csv',index=False); print(out.round(1).to_string())
