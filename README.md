# Local LLM optimizing test

Running mixture-of-experts models that are much larger than memory on a 16 GB MacBook Pro (M2 Pro, 19-core GPU, 512 GB SSD).
The always-used weights stay in memory and the experts stream from the SSD, through a patched llama.cpp.

**Status: experimental.** Everything was measured on one Mac.

## Results so far

| Qwen3.8-Flash-Next (125B), GSQ-RCO Q2_0 | First run | Now |
|---|---:|---:|
| Six mixed topics, 1,020 tokens, temperature 0 | not measured | **17.5 tok/s** |
| Strict quiz, mostly maths, 9,121 tokens in one session | not measured | 25.2 tok/s (before the latest GPU kernels) |
| Three short prompts | 7.8 tok/s | 20.8 tok/s (before the latest GPU kernels) |
| Peak system memory taken by the model | 11.8 GB at its worst | **8.8 GB** |
| Prompt of 1,492 tokens | not measured | 104 tok/s |

Memory is the wired memory of the whole system above idle (`tools/memwatch.py`). The "footprint" of the process misses most of it.
Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, reached 25.5 tok/s on the three short prompts.

## What the patch does

`moe-streaming-metal.patch` applies to llama.cpp `b13810`. Each part is off unless its variable is set.

| Variable | Effect |
|---|---|
| `GGML_METAL_KEEPALIVE=1` | Keeps the GPU clock up between the short per-layer graphs. About 1.6x on its own in one test. |
| `LLAMA_MOE_CACHE_UNIFIED=1` | Reads experts from the SSD straight into shared memory, without a staging copy on the GPU. |
| `LLAMA_MOE_CACHE_LOOKAHEAD=k` | Predicts the next layer's experts with its own router and reads them while the GPU works. The output does not change. |
| `LLAMA_MOE_CACHE_BIAS=d` | Cache-aware routing: prefers an expert in memory over one that needs a read when their router logits are within `d`. **This changes the output slightly.** |
| `GGML_METAL_SPIN_US=n` | Polls for a finished GPU graph for up to n microseconds before sleeping. |
| `GGML_METAL_CHUNK=n` | Graph nodes per GPU command buffer. |
| `GGML_METAL_Q2_0_NB10=1`, `GGML_METAL_Q2_0_HALF=1` | Faster kernels for the 2-bit experts. |
| `GGML_METAL_MMA_HEADROOM=1` | Leaves room for other threads in the few-row kernels, replaces `DBG_SKIP_MMA`. |
| `GGML_METAL_REORDER_WIDE=1`, `GGML_METAL_TOPK_CACHE=1`, `GGML_METAL_MOE_REDUCE_10=1` | Fewer and more parallel GPU dispatches per layer. |
| `LLAMA_MOE_CACHE_BORROW=1` | Lends the prompt compute buffer to the expert cache between prompts, also on Metal. |
| `DBG_SKIP_MMA=prefix` | Uses the mat-vec kernels for tensors with this name prefix. |
| `LLAMA_MOE_CACHE_PROF=1`, `GGML_METAL_PROF=1..3` | Timing output. |

It also has a faster Q2_0 matrix-vector kernel.

### Cache-aware routing on Flash-Next

Teacher-forced on 399 tokens of prose and maths (an earlier version of this page said code too, the text was cut off before it), 4.5 GB cache, 3 tokens per step, compared with the same model without the preference:

| `d` | SSD reads per token | KL divergence | Same top token | Perplexity on the answers | Time per step |
|---:|---:|---:|---:|---:|---:|
| 0 | 191 MB | 0 | 100% | x1 | 225 ms |
| 0.4 | 112 MB | 0.0065 | 97.5% | not split out | 169 ms |
| 0.6 | 89 MB | 0.0092 | 98.0% | x0.998 | 146 ms |
| 0.8 (default) | 71 MB | 0.0150 | 96.7% | x1.002 | 140 ms |
| 1.0 | 58 MB | 0.0205 | 96.0% | x1.005 | 131 ms |

The rows from 0.6 on only prefer experts that the text has already used. Prompts are read in large batches, which do not use the preference.
This is a small sample. It has not been checked on standard benchmarks yet.

On a second text of 599 tokens that starts with two code samples, `d = 0.8` gave 52 MB per token instead of 168, KL 0.0118, the same top token 96.8% of the time, and perplexity x0.993 on the answers.
`LLAMA_MOE_CACHE_PROTECT=4` raised the same top token to 98.2% and cost about 7% speed.

Strict quiz of 22 questions (`tools/quiz`, code is run in a sandbox): 20 right with the preference on. With it off, 17 questions are done so far, 16 right, the same score as with it on.

Tried and dropped: sharing one pass over an expert's weights between drafted tokens (correct, but slower on this GPU),
llama.cpp's CPU share for cache misses (page faults), and caches above about 7 GB (over the Metal working set limit).

## Rebuild

```bash
git clone --depth 1 -b b13810 https://github.com/ggml-org/llama.cpp engine/src
cd engine/src && git apply ../../moe-streaming-metal.patch
cmake -B build-arm -DCMAKE_BUILD_TYPE=Release -DGGML_METAL_EMBED_LIBRARY=ON && cmake --build build-arm -j --target llama-server
```

`llm` expects the server in `engine/app` and the models in `models/`. The models are
[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and
[ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF).
Flash-Next also goes through `tools/hc_to_q8.py`, which stores its 16-bit hyper-connection matrices as Q8_0.

## Tools

| File | Use |
|---|---|
| `llm` | Starts the server: `./llm` or `./llm flash` |
| `tools/bench.py` | Speed over three prompts |
| `tools/klcheck.cpp` | Quality cost of a setting against saved reference logits |
| `tools/simcache.py`, `tools/trace.cpp` | Expert routing traces and cache simulation |
| `tools/klsplit.py`, `tools/klrow.py` | Quality on the answers only, and SSD reads per token, from the logs |
| `tools/stepcost.cpp`, `tools/mmbench.cpp`, `tools/idbench.cpp` | GPU cost of a step, of single matrix products and of expert products |

The patch builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). Model weights keep their own licenses.
