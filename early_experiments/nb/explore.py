import os, glob, collections, pandas as pd, numpy as np
from PIL import Image
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
D=glob.glob('/kaggle/input/**/Training_labels_updated.csv',recursive=True)[0].rsplit('/',1)[0]+'/'
print(D, os.cpu_count())
tr=pd.read_csv(D+'Training_labels_updated.csv'); print(tr.shape); print(tr.round(1).to_string())
print(pd.read_csv(D+'ppm_updated.csv').to_string())
ss=pd.read_csv(D+'sample_submission.csv'); print(ss.to_string())
J=sorted(glob.glob(D+'**/*.*',recursive=True)); J=[p for p in J if p.lower().endswith(('.jpg','.jpeg','.png'))]
te=[os.path.basename(p) for p in J if 'Test' in p]; print(len(te)); print(te)
trn=[os.path.basename(p) for p in J if 'Test' not in p]; print(len(trn)); print(trn[:40])
print(collections.Counter(Image.open(p).size for p in J[::3]))
import subprocess
print(subprocess.run('pip list 2>/dev/null | grep -i -E "timm|torch|open_clip|transformers|lightgbm|scikit"',shell=True,capture_output=True,text=True).stdout)
print(subprocess.run('curl -sI https://huggingface.co | head -1',shell=True,capture_output=True,text=True).stdout)
print(subprocess.run('nvidia-smi -L',shell=True,capture_output=True,text=True))
