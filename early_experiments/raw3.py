exec(open('cv2s.py').read().split("if __name__")[0])
for c in ['ab_0.0','ad_0.0','ef1','ef2']:
    for nm,AA,ids in [('TEST',AT,tids),('train',A,sids)]:
        t=pd.DataFrame({str(d):(100*(1-at_scale(AA[c],d))).round(0) for d in [2,6.3,20,63]},index=[str(i)[4:12] if nm=='TEST' else i for i in ids]).T
        print(c,nm); print(t.to_string())
print(pd.DataFrame(Y[:,6:10],index=sids,columns=COLS[6:10]).T.round(0).to_string())
