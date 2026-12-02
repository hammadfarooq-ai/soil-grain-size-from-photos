exec(open('cv2s.py').read().split("if __name__")[0])
cs=['bg_0.0','bg_0.03','bg_0.06','bg_dark']
P,_=full_pred(A,Y,AT,cs,1,'ridge',10)
out=pd.DataFrame(P.round(1),columns=COLS); out.insert(0,'sample_id',[t[4:22] for t in tids]); print(out.to_string())
# raw physical estimate 1-A(d) for bg_0.03 at supports
for nm,AA,ids in [('test',AT,tids),('train',A,sids)]:
    print(nm); print(pd.DataFrame({str(d):(100*(1-at_scale(AA['bg_0.03'],d))).round(0) for d in [2,6.3,20,63]},index=[str(i)[:18] for i in ids]).T.to_string())
