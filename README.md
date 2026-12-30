# Local LLM optimizing test

Running mixture-of-experts models that are much larger than memory on a 16 GB MacBook Pro (M2 Pro, 19-core GPU, 512 GB SSD).
The always-used weights stay in memory and the experts stream from the SSD, through a patched llama.cpp.

**Status: experimental.** Everything was measured on one Mac.

## Mistral 5 Nano (current main model)

Mistral 5 Nano, also published as NemoChonk Nano 95B-A7B Preview, in the [GSQ-RCO builds of ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF). It uses 10 of 512 experts per layer, so it streams from the SSD like Flash-Next. No draft model, temperature 0, routing preference 0.8, mixed topics:

| Build and engine | Expert cache | Speed | Peak memory |
|---|---:|---:|---:|
| IQ2_XXS, first port | 3000 MiB | 19.3 tok/s | 7.2 GB |
| IQ2_S, first port | 3000 MiB | 16.7 tok/s | 8.0 GB |
| IQ2_S, even lending and new kernels | 1200 MiB | 16.8 tok/s | **6.1 GB** |
| IQ2_S, even lending and new kernels (`./llm`) | 2000 MiB | **18.3 tok/s** (900 tokens, five topics) | 7.1 GB |

Perplexity on human-written maths, code and questions (5 pieces of 1,024 tokens): IQ2_XXS 3.16, IQ2_S **2.79**.

- `--spec-type ngram-simple` with 6 and 6 tokens copies from the context without a draft model: an edit task went from 18.0 to 25.1 tok/s, ordinary writing did not change, same text.
- A follow-up message of 28 tokens starts after 0.8 s (1.9 s before), one of 85 tokens after 2.4 s (3.2 s).
- The new kernels against the old ones: KL 0.00002 at 3 rows, below 0.00001 at 1 row.
- The lookahead gives the same text as without it on three prompts (routing preference off, temperature 0).
- Routing preference `d = 0.8` on IQ2_XXS, 359 tokens: KL 0.0026, same top token 98.6%, perplexity x1.009, SSD reads 151 to 59 MB per token.
- Strict quiz of 22 questions, with thinking and a limit of 4,000 tokens: IQ2_S 22 right (16.6 tok/s over 14,042 tokens), IQ2_XXS 21 right (18.5 tok/s over 15,738). Flash-Next got 20 without thinking and a limit of 1,500, so it is not directly comparable.
- A 0.46 GB DFlash2 draft kept the text identical but was not faster on IQ2_XXS before the new kernels (18.3 against 19.3 tok/s) and took 1.4 GB more.
- Prompts on IQ2_S: 43 tokens in 3.0 s, 574 in 7.3 s, 26 in 2.2 s (12.5, 10.2 and 2.7 s before the split at the last user message was dropped and pieces of 8 to 31 tokens went to the GPU). KL of the GPU path for 31 tokens: 0.00009.

## Results on Qwen3.8-Flash-Next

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
| `LLAMA_DRAFT_RESERVE_BLOCK=1`, `LLAMA_LAYER_INP_EARLY=1` | Smaller compute buffers with a DFlash draft. Together with the next row, Flash-Next went from 8.8 to 7.9 GB peak (one topic). |
| `LLAMA_MOE_PROMPT_DIRECT=1`, `LLAMA_MOE_CACHE_WORKER_BUF=1`, `LLAMA_CPU_COMPUTE_RELEASE=1` | Reads prompt experts straight into shared memory and drops temporary buffers: 9.0 to 8.3 GB peak on Mistral IQ2_S, same text. |
| `LLAMA_MOE_CACHE_LEND_GROUPS=1`, `LLAMA_MOE_CACHE_LEND_NO_CLEAR=1` | Lends the prompt compute buffer to many expert groups, so that all layers get about the same share. One group used to get all of it. |
| `GGML_SCHED_EXPERT_ARENA=1` | Experimental, off: one shared area for the expert copies of a prompt. |
| `GGML_METAL_IQ_FAST=1`, `GGML_METAL_IQ_ACT=1` | Faster few-row kernels for IQ1 to IQ4_XS, with the squared ReLU inside the up projection. |
| `GGML_METAL_HC_FUSE=1`, `GGML_METAL_SSM_CONV_ROWS=1`, `GGML_METAL_GDN_SKIP_PAD=1`, `GGML_METAL_TOPK_CACHE_SIG=1` | Cheaper hyper-connection, convolution, delta-net and router steps. |
| `LLAMA_SERVER_SHORT_PROMPT=100` | Reads the last 100 or fewer new tokens of a prompt in 7-token pieces through the expert cache. |
| `GGML_OP_OFFLOAD_MIN_BATCH=8` (upstream option) | Prompt pieces that do not fit the small per-format pools of a mixed build run on the GPU, not the CPU: 31 tokens in 1.65 s instead of 7.7 s. |
| `LLAMA_MOE_PROMPT_AHEAD`, `LLAMA_MOE_PROMPT_PREDICT`, `LLAMA_MOE_CACHE_MAX_BATCH` | Experimental prompt read-ahead, off in the launcher. |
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
[ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) and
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
