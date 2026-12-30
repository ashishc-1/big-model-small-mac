#!/bin/bash
# sweep.sh: one line per configuration  LABEL CACHE_MIB LOOKAHEAD_K READS_PER_TOKEN DRAFT_MAX DRAFT_PMIN
cd "$(dirname "$0")/.."; G=models/flash-next-fast/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
export LLAMA_MOE_CACHE_PROF=1 LLAMA_MOE_CACHE_UNIFIED=1 GGML_METAL_KEEPALIVE=1 GGML_METAL_CHUNK=60 DBG_SKIP_MMA=z- KA=0 LIMIT=110
while read -r l c k r n p; do [ -z "$l" ] && continue
  LLAMA_MOE_CACHE_LOOKAHEAD=$k LLAMA_MOE_CACHE_LOOKAHEAD_READS=$r python3 tools/bench.py sw_$l ${NTOK:-150} 18181 -- -m $G -cmoe -ot per_layer_token_embd=CPU -lm mmap -lzm on -c 8192 -b 256 -ub 256 -ctk q8_0 -ctv q8_0 --moe-cache-mib $c -md models/drafts/Qwen3.8-Flash-Next-DFlash2-${DQ:-Q4_K_M}.gguf --spec-draft-n-max $n --spec-draft-p-min $p < /dev/null | grep -v ready
  grep -h moe_prof results/sw_$l.log | sed 's/moe_prof: //; s/per lookup us.*total ms/ms/' | cut -c1-190
done
