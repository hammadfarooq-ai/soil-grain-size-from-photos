exec(open('fine2.py').read().split("combos=")[0])
FT={'color':AT['color'],'sc1':scale_feats(AT,1,['gg_o','gg_c','ps_cum']),'hps':agg1('hand_ps',tids,True),'sam':sam_scal(tids,True),'grad':np.column_stack([AT[c] for c in SCAL])}
for k in ['hps','grad','sam','color','sc1']:
    sc=StandardScaler().fit(FE[k]); z=np.abs(sc.transform(FT[k])); print(f'{k:6s} test mean|z| {z.mean():.2f}  max|z| per sample:',z.max(1).round(1))
