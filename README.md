# Local LLM optimizing test

Running mixture-of-experts models that are much larger than memory on a 16 GB MacBook Pro (M2 Pro, 19-core GPU, 512 GB SSD).
The always-used weights stay in memory and the experts stream from the SSD, through a patched llama.cpp.

**Status: experimental.** Everything was measured on one Mac.

## Results so far

| Model | First run | Now | Expert cache |
|---|---:|---:|---:|
| Qwen4-35B-A3B, GSQ-RCO IQ3_XXS | 12.0 tok/s | 25.5 tok/s | 4.5 GB |
| Qwen3.8-Flash-Next (125B), GSQ-RCO Q2_0 | 7.8 tok/s | 11.7 tok/s | 4.5 GB |
| Qwen3.8-Flash-Next (125B), GSQ-RCO Q2_0 | 7.8 tok/s | 15.1 tok/s | 6.7 GB |

These speeds are averages over three short prompts with a draft model, before cache-aware routing.

## What the patch does

`moe-streaming-metal.patch` applies to llama.cpp `b13810`. Each part is off unless its variable is set.

| Variable | Effect |
|---|---|
| `GGML_METAL_KEEPALIVE=1` | Keeps the GPU clock up between the short per-layer graphs. About 1.6x on its own in one test. |
| `LLAMA_MOE_CACHE_UNIFIED=1` | Reads experts from the SSD straight into shared memory, without a staging copy on the GPU. |
| `LLAMA_MOE_CACHE_LOOKAHEAD=k` | Predicts the next layer's experts with its own router and reads them while the GPU works. The output does not change. |
| `LLAMA_MOE_CACHE_BIAS=d` | Cache-aware routing: prefers an expert in memory over one that needs a read when their router logits are within `d`. **This changes the output slightly.** |
| `GGML_METAL_CHUNK=n` | Graph nodes per GPU command buffer. |
| `DBG_SKIP_MMA=prefix` | Uses the mat-vec kernels for tensors with this name prefix. |
| `LLAMA_MOE_CACHE_PROF=1`, `GGML_METAL_PROF=1..3` | Timing output. |

It also has a faster Q2_0 matrix-vector kernel.

### Cache-aware routing on Flash-Next

Teacher-forced on 399 tokens of mixed prose, maths and code, 4.5 GB cache, 3 tokens per step, compared with the same model without the preference:

| `d` | SSD reads per token | KL divergence | Same top token | Time per step |
|---:|---:|---:|---:|---:|
| 0 | 191 MB | 0 | 100% | 225 ms |
| 0.4 | 112 MB | 0.0065 | 97.5% | 169 ms |
| 0.6 | 89 MB | 0.0096 | 97.7% | 150 ms |

This is a small sample. It has not been checked on standard benchmarks yet.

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
| `tools/stepcost.cpp`, `tools/mmbench.cpp` | GPU cost of a step and of single matrix products |

The patch builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). Model weights keep their own licenses.
