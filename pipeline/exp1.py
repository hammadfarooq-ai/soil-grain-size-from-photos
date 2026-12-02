import sys; sys.path.insert(0,'v2')
from model import *
name=sys.argv[1]; zoom=int(sys.argv[2]) if len(sys.argv)>2 else None
blocks=[int(c) for c in sys.argv[3]] if len(sys.argv)>3 and sys.argv[3] else None
npc=int(sys.argv[4]) if len(sys.argv)>4 else None
E,F=load(name,zoom,blocks,npc); print(F.shape, E.test.sum())
base=emd(Y,np.tile(Y.mean(0),(len(Y),1))).mean(); print('mean-curve baseline (in-sample)',base.round(2))
for a in ([float(x) for x in sys.argv[5].split(',')]):
    e,ids,PM,HH=cv(E,F,alpha=a,ret_heads=True); he=head_err(HH)
    print(f'alpha {a}: site-CV EMD {e.mean():.2f} median {np.median(e):.2f}')
    print('  head MAE by log2K:',' '.join(f'{l:g}:{v:.1f}' for l,v in zip(LK,he)))
    for rg,nm in [([0,1],'rungs0-1'),([2,3,4,5,6,7,8],'rungs>=2 (half res)')]:
        e2,_,_=cv(E,F,alpha=a,rungs=rg); print(f'   {nm}: {e2.mean():.2f}')
    for ctr,cte in [('Motorola Edge','Samsung A52'),('Samsung A52','Motorola Edge')]:
        e3,_,_=cv(E,F,alpha=a,cam_tr=ctr,cam_te=cte); print(f'   {ctr}->{cte}: {e3.mean():.2f} (n={len(e3)})')
