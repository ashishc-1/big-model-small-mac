import struct,sys,collections,re
f=open(sys.argv[1],'rb'); rd=lambda s:struct.unpack('<'+s,f.read(struct.calcsize('<'+s)))
def st(): n,=rd('Q'); return f.read(n)
S={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t==8: return st()
    if t==9:
        a,n=rd('IQ')
        if a==8: return [st() for _ in range(n)][:3]
        f.seek(n*struct.calcsize(S[a]),1); return f'[{n}]'
    return rd(S[t])[0]
m,v,nt,nk=rd('4sIQQ'); kv={}
for _ in range(nk): k=st().decode(); t,=rd('I'); kv[k]=val(t)
T=[]
for _ in range(nt):
    n=st().decode(); d,=rd('I'); ne=rd(f'{d}Q'); ty,off=rd('IQ'); T.append((off,n,ne,ty))
import os
al=kv.get('general.alignment',32); base=(f.tell()+al-1)//al*al; T.sort(); end=os.path.getsize(sys.argv[1])-base
sz={T[i][1]:(T[i+1][0] if i+1<len(T) else end)-T[i][0] for i in range(len(T))}; ty={t[1]:t[3] for t in T}
g=collections.Counter(); c=collections.Counter()
nl=kv.get(kv['general.architecture'].decode()+'.block_count',0); mtp=kv.get(kv['general.architecture'].decode()+'.nextn_predict_layers',0)
for n,s in sz.items():
    b=re.match(r'blk\.(\d+)\.',n); il=int(b[1]) if b else -1
    k='mtp layer' if il>=nl-mtp and il>=0 else 'experts' if '_exps' in n else 'token_embd' if n=='token_embd.weight' else 'ngram' if 'per_layer' in n else 'other weights'
    g[k]+=s
print('layers',nl,'mtp',mtp,{k:round(v/1e9,2) for k,v in g.items()},'GB')
ne=[v for k,v in kv.items() if k.endswith('.expert_count')][0]; k_=[v for k,v in kv.items() if k.endswith('.expert_used_count')][0]
ex=[(n,s,ty[n]) for n,s in sz.items() if '_exps' in n]; per=g['experts']/((nl-mtp)*ne)
print('experts',ne,'used',k_,'avg MB per expert',round(per/1e6,3),'MB per token uncached',round(per*k_*(nl-mtp)/1e6), 'ggml types',collections.Counter(t for _,_,t in ex))
if len(sys.argv) > 2:
    N={0:'F32',1:'F16',2:'Q4_0',8:'Q8_0',10:'Q2_K',11:'Q3_K_S',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',18:'IQ3_XXS',19:'IQ1_S',21:'IQ3_S',22:'IQ2_S',29:'IQ1_M',30:'BF16',42:'Q2_0'}
    a=collections.defaultdict(lambda:[0,0,collections.Counter()])
    for n,s in sz.items():
        if '_exps' in n or 'per_layer' in n: continue
        k=re.sub(r'blk\.\d+\.','blk.*.',n); a[k][0]+=s; a[k][1]+=1; a[k][2][N.get(ty[n],ty[n])]+=1
    for k,(s,c,t) in sorted(a.items(),key=lambda x:-x[1][0])[:22]: print('%8.1f MB  %3d  %s %s'%(s/1e6,c,k,dict(t)))
