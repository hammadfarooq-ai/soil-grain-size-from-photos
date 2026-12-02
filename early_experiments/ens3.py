exec(open('cv2s.py').read().split("if __name__")[0])
EF=['ef1','ef2']; BG=['bg_0.0','bg_0.03','bg_0.06','bg_dark']; AB=['ab_0.0','ab_0.03','ad_0.0','ad_0.03']; GG=['gg_o','gg_c']
CS={'all':CURVES,'ef+bg':EF+BG,'ef+ab':EF+AB,'ef+gg':EF+GG,'ef+ps':EF+['ps_cum'],'ef+bg+ab':EF+BG+AB,'ef2+bg+gg':['ef2']+BG+GG,'ef':EF}
cfgs=[(cn,a) for cn in CS for a in [1,3]]
LO={};TE={}
for cn,a in cfgs:
    e,P=loo(CS[cn],a,'ridge',10,False); LO[(cn,a)]=P; TE[(cn,a)]=full_pred(A,Y,AT,CS[cn],a,'ridge',10,False)[0]
    print(f'{cn:10s} {a} LOO {e.mean():.2f} | Mue F(2,6.3,20): {TE[(cn,a)][2,6:9].round(0)} Test: {TE[(cn,a)][9,6:9].round(0)} Aud: {TE[(cn,a)][1,6:9].round(0)}')
pickle.dump((LO,TE,cfgs),open('ens3.pkl','wb'))
