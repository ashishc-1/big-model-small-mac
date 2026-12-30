import re,sys,os,numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src=open(ROOT+'/tools/ggufinfo.py').read().split("if len(sys.argv) > 2:")[0].replace("print(","(lambda *a:None)(")
p=ROOT+'/models/flash-next-fast/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf'
sys.argv=['x',p]; exec(src); F=open(p,'rb'); r=np.random.default_rng(0)
ex=[(off,n,ne) for off,n,ne,t in T if '_exps' in n]; print('expert tensors',len(ex),ex[0][2],ex[-1][2])
H=[];Hr=[];P=np.zeros(4);z=[]
import zlib,lzma
for off,n,ne in [ex[i] for i in r.choice(len(ex),14,replace=False)]:
    sz_e=sz[n]//ne[2]; F.seek(base+off+int(r.integers(ne[2]))*sz_e); b=np.frombuffer(F.read(sz_e),np.uint8)
    bs=18 if sz_e%18==0 and (ne[0]*ne[1]//64)*18==sz_e else None
    if bs is None: print(n,'block?',sz_e/(ne[0]*ne[1])*8,'bpw'); bs=18
    q=b.reshape(-1,bs)[:,2:]; c=np.stack([(q>>s)&3 for s in (0,2,4,6)],-1).reshape(-1); h=np.bincount(c,minlength=4)/c.size; P+=h
    H.append(-(h[h>0]*np.log2(h[h>0])).sum()); by=np.bincount(q.reshape(-1),minlength=256)/q.size; Hr.append(-(by[by>0]*np.log2(by[by>0])).sum()/4)
    z.append(len(zlib.compress(b.tobytes(),1))/len(b))
print('code probabilities',np.round(P/14,3),'entropy bits/weight',round(np.mean(H),3),'by byte',round(np.mean(Hr),3),'| ideal size vs stored',round((np.mean(H)*64/8+2)/18,3),'| zlib -1',round(np.mean(z),3))
