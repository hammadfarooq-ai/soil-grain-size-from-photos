exec(open('cv2s.py').read().split("if __name__")[0])
e,P=loo(CURVES,1,'ridge',10,False)
E=np.abs(Y-P); contrib=(E[:,1:]+E[:,:-1])/2*DL
print('per-interval mean contribution:',dict(zip([f'{a}-{b}' for a,b in zip(X[:-1],X[1:])],contrib.mean(0).round(2))))
print('coarse(>=0.63) part',contrib[:,5:].sum(1).mean().round(2),' fine part',contrib[:,:5].sum(1).mean().round(2))
