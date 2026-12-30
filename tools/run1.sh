#!/bin/bash
# run1.sh LABEL MODEL NTOK extra llama args... ; prints one summary line
L=$1; M=$2; N=$3; shift 3
P=$'<|im_start|>user\nWrite a Python function that parses an ISO 8601 duration string into seconds, with error handling and three unit tests.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
cd "$(dirname "$0")/.."; S0=$(sysctl -n vm.swapusage | sed 's/.*used = \([0-9.]*\)M.*/\1/')
LLAMA_MOE_CACHE_DIRECT_IO=${DIO:-1} perl -e 'alarm 100; exec @ARGV' ${ENG:-engine/src/build-arm/bin}/llama-completion -m "$M" -fit off -ngl 99 -cmoe -ot per_layer_token_embd=CPU -lm mmap -lzm on -c 4096 -b 512 -ub 512 -n $N --temp 0 --seed 1 -no-cnv -p "$P" "$@" > results/$L.txt 2> results/$L.log
S1=$(sysctl -n vm.swapusage | sed 's/.*used = \([0-9.]*\)M.*/\1/')
echo "$L | $(grep ' eval time' results/$L.log | grep -v prompt | sed 's/.*(//;s/)//') | swap $S0 -> $S1 MB | $(grep -iE 'draft acceptance|accept' results/$L.log | tail -1 | cut -c14-150)"
