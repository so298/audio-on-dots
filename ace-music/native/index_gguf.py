"""Print checked mmap offsets of float32 tensors in a GGUF v3 file."""
import struct,sys
with open(sys.argv[1], 'rb') as f:
    def num(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize(fmt)))[0]
    def string():return f.read(num('Q')).decode('utf8')
    def val(t):
        if t==8:return string()
        if t==9:
            typ,n=num('I'),num('Q')
            return [val(typ) for _ in range(n)]
        return num({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])
    assert f.read(4)==b'GGUF' and num('I')==3
    n,m=num('Q'),num('Q'); meta={}
    for _ in range(m):
        key=string(); meta[key]=val(num('I'))
    tensors=[]
    for _ in range(n):
        name=string(); dims=[num('Q') for _ in range(num('I'))]
        assert num('I')==0, 'expected F32 model'
        tensors.append((name,dims,num('Q')))
    a=meta.get('general.alignment',32); offset=(f.tell()+a-1)//a*a
    for k,z in meta.items():
        if k.startswith('acemusic-decoder.'):print('#',k,z)
    for name,dims,off in tensors:print(name,offset+off,*dims)
