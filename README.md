# Local LLM: a 95B model on a 16 GB Mac

This runs **Mistral 5 Nano (95 billion parameters, a 34 GB file) on a 16 GB MacBook Pro at about 27 tokens per second, using about 8 GB of memory.** It comes with a small native Mac app. Nothing you type leaves the Mac.

![The app, with a question about coffee answered at 26.8 tokens per second](docs/app.jpg)

It works because a mixture-of-experts model uses only a small part of itself for each token. The parts that are always needed stay in memory. The others, the experts, are read from the SSD when they are needed, as far as possible while the GPU is busy with something else.

**Status: experimental.** It was built and measured on a single Mac. If you try it on another one, please open an issue with your numbers, good or bad.

## What you get

Measured on a 16-inch MacBook Pro with an M2 Pro (19-core GPU), 16 GB of memory and a 512 GB SSD:

| | Speed | Peak memory |
|---|---:|---:|
| Default | 27 tokens per second | 8 GB |
| Fast mode with more memory, about 1% higher perplexity | 31 tokens per second | 9 GB |

- A follow-up message starts after about half a second.
- Reading a document of 2,400 tokens takes about 9 seconds, one of 3,900 tokens about 17.
- In a chat with 7,000 tokens the speed is still 24 to 27 tokens per second, and memory stays at 8 GB.
- The speed depends on the SSD. Macs with a slower one will be slower.

## Try it without the Terminal

You need a Mac with Apple Silicon (M1 or newer), at least 16 GB of memory, macOS 15 or newer, and 39 GB of free disk space. Only an M2 Pro has been tested.

1. **[Download Local LLM](https://github.com/ashishc-1/big-model-small-mac/releases/latest)** (the zip file under "Assets", 8 MB), open the zip, and move the app to your Applications folder.
2. Open it. macOS says that it cannot check the app, because it does not come from a registered Apple developer. Click Done, then go to **System Settings > Privacy & Security**, scroll down, and click **Open Anyway**. This is needed once.
3. Click **Download Model**. It is 34 GB, can be paused, and continues after a restart. The model starts by itself when it is complete.

To get rid of it, delete the model in the app's settings, then move the app to the Trash.

## Build it yourself

You need:

- A Mac with Apple Silicon and at least 16 GB of memory, macOS 15 or newer.
- About 47 GB of free disk space (41 GB for the smaller build).
- Apple's command line tools: `xcode-select --install`

```bash
git clone https://github.com/ashishc-1/big-model-small-mac
cd big-model-small-mac
./setup.sh
```

The script builds the engine (a few minutes), downloads the model from Hugging Face (it asks first, checks the file, and can be interrupted and continued) and builds the app. It installs nothing outside the folder and needs no administrator password. `./setup.sh small` uses the 28 GB build, which is a little faster and clearly less accurate.

Then open **Local LLM.app** in the folder. `app/release.sh VERSION` builds the version for download.

## The app

- One button starts the model and shuts it down. Shutting down, closing the window, or even a crash of the app frees all of the model's memory.
- Streaming answers, thinking that you can unfold, tables, code, search, text and PDF attachments.
- Settings for thinking effort, memory (about 7, 8 or 9 GB) and speed.
- Chats are plain files in `~/Library/Application Support/LocalLLM`. The model's server listens only on this Mac, on a random port with a random key.

Prefer a browser? `./llm` starts the model with llama.cpp's own web page at `http://127.0.0.1:8080`.

## How it works

The engine is [llama.cpp](https://github.com/ggml-org/llama.cpp) `b13810` with `moe-streaming-metal.patch`. The main ideas:

1. **Prefer an expert that is already in memory** when the model's router rates it nearly as high as one on the SSD. This changes the output slightly, so its strength was chosen on one text and confirmed on another that was never used for tuning.
2. **Read experts early.** Mistral's router picks the experts of a layer before the attention of that layer runs, so their reads can start then, without guessing. For the next layer the engine guesses, and more than 9 of 10 of those reads are used.
3. **Overlap reading and computing** for long prompts: the experts of a layer are loaded while the GPU works on the step before them.
4. **Lend memory.** The large buffer for reading prompts becomes expert cache between prompts.
5. **Faster GPU code** for the 1 to 4 bit formats, the recurrent layers and the router, and less idle time between steps.
6. **Copy from the conversation** when the model repeats text, which makes editing code faster.

[docs/LAB-NOTES.md](docs/LAB-NOTES.md) has the measurements, every switch, and the ideas that did not work.

## How good are the answers?

The model is a strongly compressed version (about 2.75 bits per weight) made by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF), who report 98.7% of the original's score over five benchmarks. This project adds its own small change on top (point 1 above). Compared with unpatched llama.cpp, token by token, on text that was not used for tuning:

| | Perplexity (lower is better) | 95% interval | Same most likely token | Tokens |
|---|---:|---:|---:|---:|
| Point 1 switched off | -0.01% | -0.14 to +0.13% | 99.6% | 1,000 |
| Default | +0.5% | -0.6 to +1.7% | 95.1% | 3,000 |
| Fast mode | +0.7% | -0.6 to +2.0% | 94.3% | 3,000 |

So reading experts from the SSD costs no measurable accuracy, and preferring experts that are in memory costs little or nothing. This says how closely the output follows the unchanged model, it is not a comparison of test scores.

A small sample of well-known tests, run on this Mac with the default settings (56 questions, random but fixed choice, strict grading, code run in a sandbox):

| Test | Right |
|---|---:|
| GSM8K, school maths | 20 of 20 |
| HumanEval, Python functions | 14 of 14 |
| IFEval, following instructions (a reduced version) | 8 of 8 |
| MMLU-Pro, expert knowledge with up to 10 choices | 11 of 14 |
| Together | 53 of 56 |

An answer took 836 tokens on average with the thinking included, at 27.3 tokens per second. This sample is too small for a ranking: with 56 questions the true score could be anywhere from about 85 to 98%. The tests are public, so the model may have seen some of the questions in training. Scores from other sources use other settings and are not comparable.

Like every language model, it makes mistakes and invents facts. Check what matters.

## Thanks and licenses

This project is under the [MIT license](LICENSE). The parts below belong to others:

- [llama.cpp](https://github.com/ggml-org/llama.cpp) ([MIT](licenses/llama.cpp-MIT.txt)). `moe-streaming-metal.patch` changes it and contains parts of it.
- [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) by Google Research ([Apache 2.0](licenses/google-research-ifeval-Apache-2.0.txt)). `tools/suite/ifeval_checks.py` is a changed version of its checks.
- [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) for the compressed models, and Mistral AI for Mistral 5 Nano. The weights are not part of this repository. They come under the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md), which is close to MIT, but asks for a separate agreement if you offer the model to others as a service or your company earns more than 1 billion dollars a year.
- [MoEShift](https://github.com/davide-troiani/moeshift) (MIT) and [oMLX](https://github.com/jundot/omlx) (Apache-2.0), whose public notes on the same problem were worth reading.

Built by one person together with Claude (Anthropic).
