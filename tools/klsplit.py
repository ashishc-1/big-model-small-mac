# Splits klcheck's per-token log into answers and questions.
import math,re,sys
r=[l.rstrip('\n').split(' ',4) for l in open(sys.argv[1],errors='ignore') if l.startswith('POS ')]; role='user'; A=[]; prev=''
for a in r:
    if prev.endswith('<|im_start|>') and a[4].strip() in ('user','assistant'): role=a[4].strip()
    if role=='assistant': A.append((float(a[2]),float(a[3])))
    prev=a[4]
print(f'   answers only: {len(A)} tokens, perplexity x{math.exp(sum(v[0] for v in A)/len(A)):.4f}, KL {sum(v[1] for v in A)/len(A):.4f}')
