import sys; sys.path.insert(0,'v2')
from seg5 import *
from skimage.feature import blob_log
def blobs(img, smin=1.0, smax=12, n=24, thr=0.02):
    g=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    g=(g-cv2.GaussianBlur(g,(0,0),25)); g=(g-g.min())/(g.max()-g.min())   # flatten illumination
    b=blob_log(g,min_sigma=smin,max_sigma=smax,num_sigma=n,threshold=thr,overlap=0.5,log_scale=True)
    return b   # y,x,sigma
if __name__=='__main__':
    S=sys.argv[1]
    for sid in ['HPC_Airbus BS6-3','HPC_Kleinkummerfeld 2-3']:
        t=META[META.sid==sid].tag.iloc[0]; img=np.load(OD+t+'.npz')['img']
        b=blobs(img); r=b[:,2]*np.sqrt(2)
        print(sid, len(b), np.percentile(2*r,[10,25,50,75,90]).round(1))
        c=img[:128,:128].copy(); up=cv2.resize(c,(512,512),interpolation=cv2.INTER_CUBIC); o=up.copy()
        for y,x,s in b:
            if y<128 and x<128: cv2.circle(o,(int(x*4),int(y*4)),int(s*np.sqrt(2)*4),(255,0,0),1)
        cv2.imwrite(S+'/blob_'+sid[4:10]+'.png',cv2.cvtColor(np.concatenate([up,o],1),cv2.COLOR_RGB2BGR))
