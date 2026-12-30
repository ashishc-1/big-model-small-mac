import re,sys
t=open(sys.argv[1],errors='ignore').read(); m=int(re.search(r'misses (\d+) \|',t)[1]) if re.search(r'misses (\d+) \|',t) else 0; p=int((re.search(r'lookahead read (\d+)',t) or [0,0])[1]); n=int(sys.argv[2])
print(f'   {(m+p)*float(sys.argv[3])/n:.0f} MB read per token')
