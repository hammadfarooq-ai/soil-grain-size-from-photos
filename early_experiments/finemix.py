exec(open('v8.py').read().split("# test")[0])
Pr_v8=np.mean(Prs,0)
Pr_v7=ev(np.column_stack([FE['color'],FE['sc1']]),('ridge',10),'ratio')[1]
for w in [0,0.25,0.5,0.75,1]:
    P=Pc.copy(); P[:,:6]=np.clip(w*Pr_v8+(1-w)*Pr_v7,0,1.05)*P[:,[6]]; print('w_v8',w,'LOO',emd(Y,mono(P)).mean().round(2))
