import base64,zlib,sys
s=base64.b64encode(zlib.compress(open(sys.argv[1],'rb').read(),9)).decode()
n=int(sys.argv[2]) if len(sys.argv)>2 else 1000
parts=[s[i:i+n] for i in range(0,len(s),n)]
for i,p in enumerate(parts):
    print("open('/kaggle/working/c.txt','%s').write('%s')"%('w' if i==0 else 'a',p))
print("import zlib,base64;exec(zlib.decompress(base64.b64decode(open('/kaggle/working/c.txt').read())).decode())")
