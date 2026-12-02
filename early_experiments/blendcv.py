exec(open('samfeat.py').read())
e2,P2=loo(CURVES,1,'ridge',10,False)          # v2-type (feats3 all curves)
e6,P6=loo(['ps_cum']+SCUR,1,'ridge',10,False)  # v6-type
for w in [0,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1]:
    P=mono((1-w)*P2+w*P6); print('w_sam',w,'LOO',emd(Y,P).mean().round(2),'coarseMAE',np.abs(P[:,6:10]-Y[:,6:10]).mean().round(2))
# logit-space blend
for w in [0.3,0.5,0.7]:
    L=(1-w)*logit(P2)+w*logit(P6); P=mono(sig(L)); P[:,-1]=100; print('logit w',w,'LOO',emd(Y,P).mean().round(2))
pickle.dump((P2,P6),open('loo_p2p6.pkl','wb'))
