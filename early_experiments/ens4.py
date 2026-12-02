exec(open('cv2s.py').read().split("if __name__")[0])
LO,TE,_=pickle.load(open('ens3.pkl','rb'))
sel=[('all',1),('all',3),('ef+ps',1),('ef+ps',3)]
Pl=mono(np.mean([LO[k] for k in sel],0)); Pt=mono(np.mean([TE[k] for k in sel],0))
print('ENS LOO',emd(Y,Pl).mean().round(2))
v2=pd.read_csv('submission_v2_pooled.csv').iloc[:,1:].values; e=np.abs(Pt-v2); print('EMD(ens,v2):',((e[:,1:]+e[:,:-1])/2*DL).sum(1).round(1))
out=pd.DataFrame(Pt.round(2),columns=COLS); out.insert(0,'sample_id',tids); out.to_csv('submission_v5_ens.csv',index=False); print(out.round(1).to_string())
