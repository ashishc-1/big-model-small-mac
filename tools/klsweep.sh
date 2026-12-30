#!/bin/bash
# klsweep.sh TEXT NTOK REF : reads "BIAS PROTECT" lines, compares each with the reference logits (saved first if missing)
cd "$(dirname "$0")/.."; T=$1; N=$2; REF=$3; G=models/flash-next-fast/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
export LLAMA_MOE_CACHE_PROF=1 LLAMA_MOE_CACHE_UNIFIED=1 LLAMA_MOE_CACHE_DIRECT_IO=1 GGML_METAL_KEEPALIVE=1 GGML_METAL_CHUNK=60 GGML_METAL_SPIN_US=4000 DBG_SKIP_MMA=z- LLAMA_MOE_CACHE_LOOKAHEAD=10 LLAMA_MOE_CACHE_LOOKAHEAD_READS=2
[ -f "$REF" ] || { LLAMA_MOE_CACHE_BIAS=0 nice -n 10 engine/klcheck $G $T $REF save 4500 $N 3 2>results/kls_ref.log; python3 tools/klrow.py results/kls_ref.log $N 1.382; sleep 5; }
while read -r b p; do [ -z "$b" ] && continue; echo "bias $b, protected $p"
  LLAMA_MOE_CACHE_BIAS=$b LLAMA_MOE_CACHE_PROTECT=$p nice -n 10 engine/klcheck $G $T $REF cmp 4500 $N 3 < /dev/null 2>results/kls_${b}_$p.log; python3 tools/klsplit.py results/kls_${b}_$p.log; python3 tools/klrow.py results/kls_${b}_$p.log $N 1.382; sleep 5; done
