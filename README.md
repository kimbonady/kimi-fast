# kimi-fast ⚡

**Run Kimi-K3.1-Pro, a 2.8-trillion-parameter model, on six NVIDIA DGX Sparks.
One stream reaches TBD(default quick median) tok/s in default mode and TBD(turbo quick median) tok/s with `--turbo`
on the 30-prompt quick benchmark.**

`kimi-fast` is an inference engine written from scratch for one model on one setup:
[Kimi-K3.1-Pro (`exlr8-k1p5`)](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) with a public DSpark
drafter, on 6× DGX Spark linked by 200G RoCE. The recommended drafter is
[`firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5`](https://huggingface.co/firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5),
a version of [Inferact's DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) tuned for this checkpoint by
firecrab-io; the original drafter works too.
There is no framework underneath: a C++/CUDA engine, raw RDMA networking and a small Rust server that speaks the
OpenAI API.

**Current version · v1.8.0** ·
[Changelog](CHANGELOG.md) · [Benchmarks](docs/benchmarks.md) · [RealMark](docs/realmark.md) · [Running it](docs/running.md) ·
[Architecture](docs/architecture.md) · [Quality](docs/quality.md) · [Credits](CREDITS.md)

## ✨ What you get

- **TBD(default quick median) tok/s** median over 30 short requests with reasoning enabled, **TBD(default quick TTFT) s** to the first token
- **TBD(default C=16 load) tok/s** in total with 16 requests at once
- **TBD(default cold prefill) tok/s** prompt processing for a cold, roughly 36,000-token input on the measured configuration

- **1M tokens** of context per request (`2M` shared BF16 KV pool)
- OpenAI-compatible API with streaming, reasoning and tool calls
- **Image input**: PNG and JPEG in chat messages, read by the model's own vision encoder (see "Image input" below)
- A prefix cache that also reuses the partly filled last page of a finished turn, and cached pages with images
- A long prompt is read in chunks, so short requests, cancellations and health checks are served while it runs
- Reproducible greedy output for a request that runs alone, under the conditions in
  [docs/quality.md](docs/quality.md#4-reproducibility)
- Optional [Weightless GLP](docs/glp.md) activation projection in both modes, off by default

## 🎛️ Two modes

| | Default | `--turbo` |
|---|---|---|
| **What it does** | Runs the model as is | Stores part of the weights in 4 and 6 bits, skips minor experts on draft tokens (adaptively since `v1.6.0`), uses BF16 wire for MoE all-reduce, runs attention on tensor cores and the prompt's KDA layers in FP16 |
| **Verification** | Full target model | Opt-in approximations can change the output |
| **Speed, one stream** | TBD(default quick median) tok/s | TBD(turbo quick median) tok/s |

**Default** is lossless. The full model checks every draft token, and the compressed weights decode to exactly the
same bytes. The precision the engine runs at is written down in the [precision contract](docs/quality.md).

**`--turbo`** is opt-in and lossy. 30-question quality guard: TBD(guard result, both modes).
Tool-call checks: TBD(tool-call result, both modes). See [measurements and limitations](docs/benchmarks.md#v180-measurements).

## 🆕 New in v1.8.0

- **Default mode.** One-stream verify steps of 1 to 8 rows at long context use the faster projection
  kernels. With four or more requests at once, the verify budget goes to the most likely draft rows.
  Each rank counts only the memory it still has to allocate when it votes on router replicas.
  An explicitly smaller KV pool is now honoured.
- **`--turbo`.** Faster one-stream steps, more overlap at long context, follow-up prompts merged
  into one prefill pass, more router and shared weights replicated for prefill when memory allows,
  and less scratch memory in the FP16 KDA prefill.
- **Weightless GLP.** An optional activation projection for both modes. It is off by default and ships
  without direction files. See [docs/glp.md](docs/glp.md).

See the [changelog](CHANGELOG.md#v180-2026-12-14) for details.

## 📊 Numbers

Measured on six DGX Sparks with [speedbench](https://github.com/knapcio/speedbench).
The short test uses a 160-token limit. Most generated text in that test is reasoning.
The longer prose test allows up to 4,096 tokens per request.

| One stream | Default | `--turbo` |
|---|---:|---:|
| 30 short requests, median tok/s | TBD(default quick median) | TBD(turbo quick median) |
| First token, median ms | TBD(default quick TTFT) | TBD(turbo quick TTFT) |
| Short prose, median tok/s | TBD(default prose median) | TBD(turbo prose median) |
| Longer prose, median tok/s | TBD(default long prose median) | TBD(turbo long prose median) |

| Many streams, total tok/s | Default | `--turbo` |
|---|---:|---:|
| 4 requests at once | TBD(default C=4 load) | TBD(turbo C=4 load) |
| 16 requests at once | TBD(default C=16 load) | TBD(turbo C=16 load) |

A cold prompt of roughly 36,000 tokens took TBD(default cold TTFT) s to the first token in default mode
and TBD(turbo cold TTFT) s with `--turbo`. With the prefix in RAM that took TBD(default cached TTFT) s.
The amount of free memory at startup affects how many router layers can be replicated and can change these times.
See [benchmarks](docs/benchmarks.md#v180-measurements) for the method and earlier results.

## 🚀 Quick start

You need 6× DGX Spark on an isolated dual-rail 200G RoCE network, and about 600 GB of free disk per node.
This repository contains the engine only. The weights come from Hugging Face:

```bash
hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 --local-dir ~/models/Kimi-K3.1-Pro-exlr8-k1p5
hf download firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 --local-dir ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5
```

Build the engine and the server (CUDA with `sm_121a` support and cuBLAS, `libibverbs`, `libpng-dev` for image input, Rust
1.88 or newer):

```bash
unset EXTRA_CXXFLAGS
make -j$(nproc)
(cd front && cargo build --release --locked)
```

Start rank 0, then the same command with `--rank 1` to `--rank 5` on the other nodes:

```bash
# Replace with your 6 RoCE peer IPv4:port endpoints
PEERS="192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500"
VERBS="rocep1s0f0:3,roceP2p1s0f0:3"

./front/target/release/kimi-serve \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --draft ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 \
  --lib ./build/libkimi_fast.so \
  --host 127.0.0.1 --port 8199 \
  --rank 0 --peers "$PEERS" --verbs "$VERBS" \
  --max-model-len 1048576 --kv-cache-tokens 2097152
```

The API then answers on `http://127.0.0.1:8199/v1/chat/completions`. It has no built-in authentication, so keep
it on localhost or behind a tunnel.

[docs/running.md](docs/running.md) covers the rest: faster boot with pre-packed weights, network requirements,
the optional NVMe prompt cache, memory rules and how to repeat the benchmarks. With pre-packed weights the drafter
comes from the pack files, not from `--draft`: pack the drafter you want to use
([docs/running.md](docs/running.md#choose-the-drafter)).

## 🖼️ Image input

Image input needs one extra file, `vision.kimi`, with the weights of the model's vision encoder. Build it once. The
script downloads only the two upstream files that hold the encoder (`853 MiB` from
[`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) at a pinned revision), checks them and
packs them:

```bash
python3 scripts/fetch_and_pack_vision.py --out <pack dir>/vision.kimi
```

Place `vision.kimi` alongside a [rank pack](docs/running.md#pack-the-weights-for-a-fast-boot).
If several ranks have matching copies, the engine chooses the eligible rank with the most free memory.
Ties go to the lowest rank. Without an eligible tower the server runs in text-only mode.
Use `--cache-dir` for the download directory and `--local-dir` for existing downloads.
After a restart, check `/v1/models` for `"vision": true`.

Send an image as a base64 data URL in a user message (this example uses `jq` to build the JSON):

```bash
base64 -w0 image.png | jq -Rs '{messages:[{role:"user",content:[{type:"image_url",image_url:{url:("data:image/png;base64,"+.)}},{type:"text",text:"What is in this image?"}]}],max_tokens:128}' | curl -sS http://127.0.0.1:8199/v1/chat/completions -H 'Content-Type: application/json' --data-binary @-
```

- PNG and JPEG only, no remote URLs. Up to `8` images and `16,777,216` pixels per request, up to `8 MiB` per image.
  Requests over a limit get `400`; `429` and `503` mean "busy, retry later".
- A small image is answered in about `1.3–1.7 s`, a `1920x1080` image in `5.4–5.6 s`. A follow-up turn about the
  same image reuses the prompt cache.
- Tested with synthetic images whose answers are known (text, colours, positions, digit grids, several images, a
  three-turn conversation), not on real-world photographs. Details and memory use:
  [docs/running.md](docs/running.md#image-input).

## 🗺️ What's inside

| path | what it is |
|---|---|
| `front/` | The Rust server: OpenAI API, streaming, chat template, scheduler, `/metrics` |
| `src/`, `kernels_v5/` | The engine itself: all 93 layers as CUDA kernels |
| `prefill_v7/` | Fast prompt reading |
| `comm_v5/` | Networking between the six Sparks over raw RDMA |
| `ctx_v6/` | The context memory, split across the six Sparks |
| `sched_v7/` | Running many requests at once, plus the prompt cache |
| `dspark_tree/`, `spec_boost_v7/` | Speculative decoding: the drafter guesses ahead, the model checks |
| `pack_v6/` | Pre-packed weights for a fast boot |
| `vision_v1/` | The image encoder (vision tower) kernels and the `vision.kimi` loader |
| `nvme_cache_v8/` | Optional prompt cache on disk |
| `bench/`, `results/` | Component tests and archived benchmark results |
| `scripts/` | Cluster start/stop script, steady-state probe and CI checks |

## 📚 Docs

| file | contents |
|---|---|
| [docs/running.md](docs/running.md) | Building, launching, flags and repeating the benchmarks |
| [docs/benchmarks.md](docs/benchmarks.md) | Every table, the method and comparisons between versions |
| [docs/realmark.md](docs/realmark.md) | Long-context agentic quality and multi-lane RealMark runs (default and `--turbo`) |
| [docs/architecture.md](docs/architecture.md) | How the engine is put together |
| [docs/quality.md](docs/quality.md) | What precision the engine runs at and how exactness is verified |
| [docs/internals.md](docs/internals.md) | What the default mode and `--turbo` do under the hood |
| [docs/glp.md](docs/glp.md) | Optional Weightless GLP activation projection |
| [CHANGELOG.md](CHANGELOG.md) | What changed in each release |

## 🙏 Credits and license

The code is released under the [MIT License](LICENSE). No model weights are distributed here; they stay under
their upstream licenses.

This engine stands on other people's work: **Kimi-K3.1-Pro** by Moonshot AI, the **`exlr8-k1p5`** checkpoint by
Kindling AI & Tessera, the **DSpark** drafter by Inferact & Red Hat AI Speculators, and its **`exlr8-k1p5`-tuned
version** by firecrab-io (`@nakotobuse` on X). Several kernels of the default mode and of `--turbo`, the image encoder kernels and the compact MLA mirror were
written by **Neon**. The optional GLP support reads the steering-vector format of
[Weightless](https://github.com/msuiche/weightless) by Matt Suiche. The full list
is in [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE).
