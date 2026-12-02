exec(open('samfeat.py').read())
cs=['ps_cum']+SCUR
P=full_pred(A,Y,AT,cs,1,'ridge',10,False)[0]
out=pd.DataFrame(P.round(2),columns=COLS); out.insert(0,'sample_id',tids); out.to_csv('submission_v6_sam.csv',index=False); print(out.round(1).to_string())
