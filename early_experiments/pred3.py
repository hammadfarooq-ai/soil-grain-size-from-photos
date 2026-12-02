exec(open('cv2s.py').read().split("if __name__")[0])
cs=CURVES
P,_=full_pred(A,Y,AT,cs,1,'ridge',10,False)
e,Pl=loo(cs,1,'ridge',10,False); print('LOO',e.mean().round(2))
out=pd.DataFrame(P.round(2),columns=COLS); out.insert(0,'sample_id',tids); out.to_csv('submission_v2_pooled.csv',index=False)
print(out.round(1).to_string())
v1=pd.read_csv('submission_v1.csv'); B=mono((v1.iloc[:,1:].values+P)/2); o=pd.DataFrame(B.round(2),columns=COLS); o.insert(0,'sample_id',tids); o.to_csv('submission_v3_blend.csv',index=False)
