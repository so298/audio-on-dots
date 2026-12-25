import struct,sys,json,collections
with open(sys.argv[1],'rb') as f:
 def num(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize(fmt)))[0]
 def string(keep=True):
  n=num('Q')
  if keep:return f.read(n).decode('utf8')
  f.seek(n,1)
 def val(t,keep=True):
  if t==8:return string(keep)
  if t==9:
   typ,n=num('I'),num('Q')
   if not keep and typ!=8:
    f.seek(n*struct.calcsize({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[typ]),1);return
   for i in range(n):val(typ,False)
   return
  return num({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])
 assert f.read(4)==b'GGUF' and num('I')==3
 n,m=num('Q'),num('Q');kv={}
 for i in range(m):
  name=string(); typ=num('I')
  v=val(typ,not name.startswith('tokenizer'))
  if name.startswith('acemusic-dit.') or name=='general.alignment':kv[name]=v
 ts=[]
 for i in range(n):
  name=string();dims=[num('Q') for _ in range(num('I'))];typ=num('I');off=num('Q');ts.append((name,off,typ,dims))
 a=kv.get('general.alignment',32);base=(f.tell()+a-1)//a*a
 for k,v in kv.items():
  print('#',k,v)
 for name,off,typ,dims in ts:print(name,off+base,typ,*dims)
