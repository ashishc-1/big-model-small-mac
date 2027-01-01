# Lab notes

Everything here was measured on one MacBook Pro (M2 Pro, 19-core GPU, 16 GB, 512 GB SSD, about 3.4 GB/s of reads). Numbers from different engine versions are marked as such, and small samples are called small.

"Memory" is the wired memory of the whole system above idle (`tools/memwatch.py`). The "footprint" of the process misses most of it.

## Mistral 5 Nano (current main model)

Mistral 5 Nano, also published as NemoChonk Nano 95B-A7B Preview, in the [GSQ-RCO builds of ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF). It uses 10 of 512 experts per layer, so it streams from the SSD like Flash-Next. IQ2_S build, no draft model, temperature 0, five mixed topics, 600 tokens, nothing else running:

| Routing preference | Expert cache | SSD reads per token | Speed | Peak memory | Perplexity, tuning text | Perplexity, held-out text |
|---|---:|---:|---:|---:|---:|---:|
| 0 (exact) | | about 200 MB | | | 3.568 | 2.553 |
| 0.8 | 2500 MiB | 91 MB | 21.9 tok/s | 8.2 GB | -0.8% | +0.1% |
| **1.2 (default)** | 2500 MiB, now 1850 | 68 MB | **26.0 tok/s** | **8.0 GB** | +1.0% | -0.6% |
| 1.6 (fast mode) | 2500 MiB | 54 MB | 27.6 tok/s | 8.0 GB | +0.9% | +1.1% |
| 1.6 (fast mode) | 3500 MiB | 45 MB | 29.2 tok/s | 9.0 GB | | |
| 2.4 (not offered) | 2500 MiB | 35 MB | 28.9 tok/s | 7.8 GB | +6.6% | +5.0% |

Rows 1.2 and 1.6 are with the newest engine and `--spec-type ngram-simple` as in the app, 0.8 and 2.4 with the one before it. The first port ran at 16.7 tok/s with 8.0 GB. Both texts are 900 tokens of human-written maths, code and exam questions that change topic often, read in steps of 3 tokens. SSD reads are from the speed runs, except the first row.

Newest engine (1 January 2027), fixed cache 1850 or 2850 MiB, the same five topics, other programs open: preference 1.2 **26.7 tok/s at 8.1 GB**, preference 1.6 with 2850 MiB **30.9 tok/s at 9.0 GB**. In a session with two documents it wrote at 24.5 to 27.0 tok/s with 7,000 tokens in use (20.7 to 21.8 before), at 7.9 GB.

One lesson about memory: a first version of the new attention kernel raised the wired memory by 1.05 GB, although no buffer grew. It indexed arrays of matrices in loops that the compiler did not unroll, which the driver probably backs with stack memory for every possible thread. With unrolled loops the extra memory was gone (7.8 to 7.9 GB with and without the kernel).

`tools/suite`, quick tier, 1 January 2027, default settings, thinking on, temperature 1.0, min_p 0.005, output limits of 6,768 to 7,536 tokens: GSM8K 20 of 20, HumanEval 14 of 14, IFEval 8 of 8 (20 of its 25 instruction types are implemented), MMLU-Pro 11 of 14 (two wrong, one without an answer at the limit). 53 of 56 in all, 95% interval 85.4 to 98.2%, 27.3 tok/s, 32 minutes.

Comparison with unpatched llama.cpp `b13810` (1 January 2027, `tools/klcheck.cpp`, one token per step, 3,000 tokens of the held-out text, of which the first 900 had been used before to confirm settings; intervals from blocks of 50 tokens):

| | Tokens | KL, mean | KL, median | Same top token | Perplexity | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Preference off | 1,000 | 0.0002 | 0.0000 | 99.6% | -0.01% | -0.14 to +0.13% |
| 1.2, 1850 MiB (default) | 3,000 | 0.032 | 0.0042 | 95.1% | +0.47% | -0.58 to +1.70% |
| the same, only the 2,100 tokens never used before | 2,100 | 0.026 | 0.0039 | | +0.90% | -0.34 to +2.36% |
| 1.6, 2850 MiB (fast mode) | 3,000 | 0.040 | 0.0057 | 94.3% | +0.69% | -0.57 to +2.03% |
| the same, only the 2,100 tokens never used before | 2,100 | 0.034 | 0.0055 | | +1.16% | -0.21 to +2.69% |
| Unpatched llama.cpp, experts on the CPU instead of the GPU | 200 | 0.0025 | 0.0006 | 97.0% | -0.36% | -1.84 to +0.66% |

With the preference off, the patch is ten times closer to unpatched llama.cpp on the GPU than llama.cpp's own CPU path is. The preference changes the output by more than rounding does. Its cost in perplexity cannot be told from zero with this much text, and is below about 2.7% even at the upper end.

What did not hold up:

- Per-layer strengths. Layers differ a lot in what a swapped expert costs, and a tuned profile beat the uniform setting on the tuning text (KL 0.042 against 0.044 at the same reads). On the held-out text it lost (0.073 against 0.061), so the setting is uniform.
- A miss budget (the best missing expert is always loaded), protecting the top 3 experts, and a preference on the weights in place of the logits: on the same line of accuracy against reads, or slightly worse.
- Cache policies that learn from the router scores of all 512 experts: 77 misses per token against 74 today and 44 with perfect knowledge (`tools/cachelab.py`).
- Loading the next token's experts early, while the SSD is idle at the end of a step (`tools/probedump.cpp`, `tools/probelab.py`). The first six expert layers cause most of the waiting and follow the token itself. A linear predictor from the hidden state before block 39, trained on 20,480 tokens and tested on other text, foresees 19 to 28% of their misses with four reads per layer, and 25 to 36% of those reads are useful. A table from the next token itself, if it were known, gives 20 to 28% and 29 to 56%. Simulations say that about 60 to 75% must be useful to gain anything.
- Perfect prediction inside a token would end just under 25 tok/s at 91 MB per token, so fewer reads matter more than earlier ones.

Perplexity on human-written maths, code and questions (5 pieces of 1,024 tokens): IQ2_XXS 3.16, IQ2_S **2.79**.

- `--spec-type ngram-simple` with 6 and 6 tokens copies from the context without a draft model: an edit task runs at 29 tok/s, ordinary writing did not change.
- A follow-up message of 28 tokens starts after 0.7 s (1.9 s before), one of 85 tokens after 2.4 s (3.2 s).
- The new kernels against the old ones: KL 0.00002 at 3 rows, below 0.00001 at 1 row.
- The lookahead gives the same text as without it on three prompts (routing preference off, temperature 0).
- Routing preference `d = 0.8` on IQ2_XXS, 359 tokens: KL 0.0026, same top token 98.6%, perplexity x1.009, SSD reads 151 to 59 MB per token.
- Strict quiz of 22 questions (`tools/quiz`), with thinking and a limit of 4,000 tokens: IQ2_S got 22 right each time, on the first port, after the early loading, and with preference 1.2 (that run has 16 answers from one engine version and 6 from the next), and on the engine of 1 January 2027 (28.1 tok/s over 14,126 tokens, nothing swapped). IQ2_XXS got 21. Flash-Next got 20 without thinking and a limit of 1,500, so it is not directly comparable. Twenty-two questions are a check for damage, not a benchmark.
- A 0.46 GB DFlash2 draft kept the text identical but does not pay: with the current engine 21.5 tok/s at 9.0 GB, while the same memory spent on the expert cache gives 23.4.
- Prompts on IQ2_S, 2,448 tokens (25.8 s at first), with the peak memory of the run:

  | Version | Time | Peak | Fixed cache |
  |---|---:|---:|---:|
  | Reads, then computes | 14.0 s | 8.0 GB | 2500 MiB |
  | Overlap, one expert buffer | 11.3 s | 7.8 GB | 2500 MiB |
  | Overlap, two buffers | 10.2 s | 8.7 GB | 2500 MiB |
  | Overlap, two buffers, guessing the next layer | 8.7 s | 8.6 GB | 2500 MiB |
  | **The same with a smaller fixed cache (default)** | **9.0 s** | **7.9 GB** | 1850 MiB |

  The larger buffer is lent to the expert cache between prompts, so writing stays as fast (26.4 against 26.1 tok/s, side by side). KL of a block of 360 tokens against single steps of 3: 0.00007 (0.00009 without the overlap). 90% of the guessed experts are used.
- A session of five turns with two documents, up to 7,050 tokens in use: 8.0 GB at the peak and at the end, nothing swapped, 22.5 tok/s at 3,000 tokens and 21 to 22 at 7,000.

## Results on Qwen3.8-Flash-Next

| Qwen3.8-Flash-Next (125B), GSQ-RCO Q2_0 | First run | Now |
|---|---:|---:|
| Six mixed topics, 1,020 tokens, temperature 0 | not measured | **17.5 tok/s** |
| Strict quiz, mostly maths, 9,121 tokens in one session | not measured | 25.2 tok/s (before the latest GPU kernels) |
| Three short prompts | 7.8 tok/s | 20.8 tok/s (before the latest GPU kernels) |
| Peak system memory taken by the model | 11.8 GB at its worst | **8.8 GB** |
| Prompt of 1,492 tokens | not measured | 104 tok/s |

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
| `GGML_METAL_ENCODE_AHEAD=1`, `LLAMA_ONE_OUTPUT=1`, `LLAMA_GDP_ONE=1` | One-token steps: the next GPU work is encoded before it is needed, and the recurrent layers skip copies and padding. |
| `LLAMA_MIN_P_FIRST=1` | Sampling cuts by `min_p` before it sorts 262,144 logits: 0.04 ms per token in place of 0.48. |
| `GGML_METAL_BIN_FLAT=1`, `GGML_METAL_HC_PROMPT=1`, `LLAMA_HC_UPDATE_LAST=1`, `GGML_METAL_IQ_MM=1`, `GGML_METAL_GDN_BLOCK=1`, `LLAMA_GDP_CONV_COLS=1`, `LLAMA_GDP_STEPS=1`, `GGML_METAL_BF16_FULL=1` | About 40% less GPU time while reading prompts. |
| `LLAMA_MOE_CACHE_BIAS_SCALE`, `LLAMA_MOE_CACHE_MISS_BUDGET`, `LLAMA_MOE_CACHE_BUDGET_RANK`, `LLAMA_MOE_CACHE_BIAS_MODE` | Experiments with the routing preference, off: see "What did not hold up". |
| `LLAMA_MOE_CACHE_EARLY_DEFER=1`, `GGML_METAL_CHUNK_FIRST=16` | The GPU starts the attention at once, the expert lookup runs next to it. |
| `LLAMA_MOE_CACHE_EARLY=1`, `LLAMA_MOE_CACHE_EARLY_SKIP=1`, `LLAMA_MOE_CACHE_EARLY_PHASES=1` | NemoChonk picks its experts before the attention, so their reads start there, without guessing. Cached experts run while missing ones load. |
| `GGML_METAL_IQ_MMA=1`, `GGML_METAL_IQ_SHARE=1`, `GGML_METAL_IQ_PARTS=1` | Faster steps of 3 to 8 rows, an expert shared by several tokens is computed once. |
| `GGML_METAL_EVENT_SYNC=1` | Waits for the GPU on a shared event: shorter gaps between CPU and GPU work. |
| `LLAMA_ROUTER_BF16=1` | Keeps router matrices in 16 bits when that loses nothing. |
| `GGML_SCHED_EXPERT_ARENA=1` | On for Mistral with prompt blocks of 3,072 tokens: one shared area for the expert copies of a prompt. |
| `GGML_METAL_IQ_FAST=1`, `GGML_METAL_IQ_ACT=1` | Faster few-row kernels for IQ1 to IQ4_XS, with the squared ReLU inside the up projection. |
| `GGML_METAL_HC_FUSE=1`, `GGML_METAL_SSM_CONV_ROWS=1`, `GGML_METAL_GDN_SKIP_PAD=1`, `GGML_METAL_TOPK_CACHE_SIG=1` | Cheaper hyper-connection, convolution, delta-net and router steps. |
| `LLAMA_SERVER_SHORT_PROMPT=100` | Reads the last 100 or fewer new tokens of a prompt in 7-token pieces through the expert cache. |
| `GGML_OP_OFFLOAD_MIN_BATCH=8` (upstream option) | Prompt pieces that do not fit the small per-format pools of a mixed build run on the GPU, not the CPU: 31 tokens in 1.65 s instead of 7.7 s. |
| `GGML_METAL_FA_MQA=1` | Attention layers whose heads share one key/value head: all heads in one kernel, which reads and decodes the keys and values once. Matters in long chats. |
| `LLAMA_MOE_CACHE_EARLY_PART=250` | If the reads of a layer are not done after 250 us, the cached experts are computed first and the missing ones after them. |
| `LLAMA_GRAPH_KEEP=7` | Keeps the graphs of steps with 2 to 8 tokens, so that switching between drafts and single tokens rebuilds nothing. |
| `LLAMA_MOE_PROMPT_EARLY=1`, `LLAMA_MOE_PROMPT_EARLY_GUESS=1` | Long prompts: reads the experts of a layer while the GPU computes, and guesses those of the next one. `LLAMA_MOE_PROMPT_EARLY_PLACES=1` needs less memory and is slower. |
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

## Flash-Next model files

`./llm flash` expects [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (Q2_0) in `models/flash-next-fast`, after `tools/hc_to_q8.py`, which stores its 16-bit hyper-connection matrices as Q8_0. `setup.sh` does not fetch it.

## Tools

| File | Use |
|---|---|
| `llm` | Starts the server: `./llm` or `./llm flash` |
| `tools/bench.py` | Speed over three prompts |
| `tools/klcheck.cpp` | Quality cost of a setting against saved reference logits |
| `tools/longbench.py`, `tools/memwatch.py`, `tools/sametext.py`, `tools/edgetest.py` | Speed and memory over several topics, same text with a switch on and off, many prompt sizes |
| `tools/routerdump.cpp`, `tools/cachelab.py` | Records router scores and replays cache policies on them |
| `tools/quiz`, `tools/suite` | A strict quiz, and an offline suite of GSM8K, MMLU-Pro, HumanEval and IFEval (the test data is not included) |
| `tools/simcache.py`, `tools/trace.cpp` | Expert routing traces and cache simulation |
| `tools/klsplit.py`, `tools/klrow.py` | Quality on the answers only, and SSD reads per token, from the logs |
| `tools/stepcost.cpp`, `tools/mmbench.cpp`, `tools/idbench.cpp` | GPU cost of a step, of single matrix products and of expert products |
