import base64,sys
s=open(sys.argv[1],'rb').read()
print("exec(__import__('zlib').decompress(__import__('base64').b64decode('"+base64.b64encode(__import__('zlib').compress(s,9)).decode()+"')).decode())")
