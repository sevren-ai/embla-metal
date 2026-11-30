# embla-metal

A Metal engine for the Embla models on Apple silicon, tuned for the M5 Pro and the iPhone 18 Pro.
No dependencies: the 4-bit weights are memory-mapped straight into Metal, the engram table is read
from the SSD, and each token is one pipelined pass of a few wide kernels.

## Models

| Model | Weights | Released | Download |
|---|---|---|---:|
| Embla 1.1 | [sevren-ai/Embla1-1-4bit](https://huggingface.co/sevren-ai/Embla1-1-4bit) | 2026-12-01 | 5.3 GB |
| Embla 1 | [sevren-ai/Embla1-4bit](https://huggingface.co/sevren-ai/Embla1-4bit) | 2026-11-13 | 5.6 GB |

The `embla` command uses the newest model in this table that is downloaded, so Embla 1.1 unless
only Embla 1 is; `--model` picks another. The engine takes its shape from the checkpoint's
`config.json` (see [Model support](#model-support)), so a new model is a row here once the engine
runs its options.

## Chat with it on a Mac

On a Mac with Apple silicon, macOS 15 or later and Xcode (or the Command Line Tools,
`xcode-select --install`):

```bash
git clone https://github.com/sevren-ai/embla-metal && cd embla-metal
swift run -c release embla download        # Embla 1.1 into the Hugging Face cache
swift run -c release embla serve --open    # a local server, and the chat page in your browser
```

For another model, name its weights: `embla download sevren-ai/Embla1-4bit`, then
`embla serve --model sevren-ai/Embla1-4bit --open`.

The first `swift run` builds for a minute or so. `serve` listens only on this Mac at
`http://127.0.0.1:8080`: a chat page at `/` and an OpenAI-compatible API at `/v1`
(`chat/completions`, `completions`, `models`; streamed or not). OpenAI clients can use
`base_url="http://127.0.0.1:8080/v1"`; an API key is not required. A conversation's earlier turns
come from the prefix cache, reported as `usage.prompt_tokens_details.cached_tokens`. Options: `--port`, `--host`,
`--context` (the longest conversation in tokens, default 32768) and `--model` (a repo in the
cache, or a directory).

**Keep the server on its default loopback address.** It has no authentication or TLS and permits
cross-origin browser requests, so an API key provides no protection. Do not expose it directly to
a local network or the internet. If remote access is necessary, put it behind an appropriately
configured authenticated TLS reverse proxy and restrict access to trusted clients.

The Embla models think before they answer: the reasoning streams as `reasoning_content`, the answer as
`content`. Sampling defaults to temperature 0.6 and top-p 0.95; `temperature: 0` is greedy. One
request runs at a time.

Send `tools` as in OpenAI's API, and a call comes back as `tool_calls` with
`finish_reason: "tool_calls"` (in a stream, each call whole in one delta). Send the results back
as `tool` messages. `tool_choice` is `"auto"`, `"none"`, `"required"` or a named function: a
forced call still reasons first, then the reply continues from the call's opening tag. A named
function, or `parallel_tool_calls: false`, keeps the first call and drops any others. Send a
reply's `reasoning_content` back with its `tool_calls`: the template keeps the reasoning of the
turns since the last user message, so without it the next request cannot take that reply from
the prefix cache (OpenAI's SDK leaves it out unless you add it).

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is the capital of Denmark?"}]}'
```

## Speed

Tokens a second by context, on real text, 128 new tokens.

**Embla 1** (November 2026):

| context | 1k | 4k | 8k | 16k | 32k |
|---|---:|---:|---:|---:|---:|
| M5 Pro, decode | 339 | 328 | 321 | 311 | 290 |
| M5 Pro, prompt | 10.4k | 12.2k | 12.6k | 12.6k | 12.1k |
| iPhone 18 Pro, decode | 166 | 163 | 161 | 155 | 145 |

A 1024-token prompt then 256 new tokens: 862 ms on the M5 Pro, 1772 ms on the iPhone 18 Pro.
Prompts on the iPhone run at 4.7-5.1k tokens a second. Sampling costs ~2% against greedy decoding.

**Embla 1.1** (December 2026), which runs layers 8 to 15 twice:

| context | 1k | 4k | 8k | 16k | 32k |
|---|---:|---:|---:|---:|---:|
| M5 Pro, decode | 271 | 261 | 262 | 254 | 241 |
| M5 Pro, prompt | 8.1k | 9.4k | 9.6k | 9.5k | 9.2k |

## How it works

- **Decode:** one pass a token of ~220 dependent dispatches, the next token's work encoded while
  the current one runs; the CPU reads the next token's engram rows from the SSD in between. The
  MoE down projections are read from a neuron-major copy (1.7 GB) on Macs and 12 GB iPhones, and
  as published on 8 GB iPhones, where the copy and the weights do not fit together; `EMBLA_NM=0`
  or `1` overrides the choice.
- **Prefill:** batched, up to 2048 tokens at a time, the matrices as 4-bit GEMMs on the neural
  accelerators (Metal 4 tensor ops) where the GPU has them (M5 and A19 on), simdgroup matrices
  before. `EMBLA_NAX=0` or `1` overrides the detection.
- **Attention:** sliding, full and sparse layers; the full layers' keys and values cached in int8;
  past 1152 tokens the sparse layers attend the 1024 highest-scoring keys and the 128 latest.
- **Sampling:** temperature and top-p in the step's last kernel (Gumbel-max over the nucleus), so
  decoding stays pipelined.
- **Prefix cache:** a prompt that starts like an earlier one, such as a conversation's next turn
  or another conversation with the same instructions, computes only what is new. Nothing to call:
  `generate` finds the longest cached start itself. It keeps the live sequence and a store of
  earlier ones in blocks of 128 positions, shared between sequences that start the same: every
  block keeps the full layers' keys and values (2.6 KB a token), and a checkpoint block also keeps
  the sliding layers' window (4 MB). Checkpoints are only at turns, a block end just before each
  prompt's and each reply's end (one or two a request, however long the prompt), which is where
  a sequence resumes. The least recently used go past `prefixCacheLimit` (`EMBLA_CACHE_MB`,
  default 512). On the M5 Pro a 5k-token
  conversation's next turn starts in 20 to 23 ms instead of 430, also after other conversations
  ran. With every prompt run as decode steps (`EMBLA_BATCH=0`) a cache hit is bit-identical to
  computing from scratch (`embla-bench cache`); with the batched prefill, a reused reply was
  computed by decode steps, so greedy continuations can part at near-ties. `EMBLA_PREFIX_CACHE=0`
  turns it off.
- **Checked** against a reference implementation's logits step by step (`embla-bench check`).

## Model support

The engine reads the model's shape from the checkpoint's `config.json` (`ModelConfig`): its layer
kinds, MLP kinds, K/V sources, AttnRes blocks and sizes. The plans, buffers and per-token layouts
derive from it. `Engine.check` refuses, by name, a config option the engine does not run or a shape
its kernels are not written for, rather than running it wrong.

- **Embla 1:** sliding, full and sparse attention layers, MoE and dense MLPs, the engram table
  after layer 0 and AttnRes mixes over blocks of 4 layers.
- **Embla 1.1:** Embla 1's options and an encoder block range run twice (`loop_config`; the second
  pass has its own pseudo-queries and sliding K/V rings, and each looped block then has a second
  source b* = b + loop_alpha (b' - b), weighted by later mixes with logit offsets of their own),
  routers that read a mix of their own (`router_mix_layers`), a full layer that projects its K/V from
  its own mix (`kv_mix_layers`) and layers without an MLP. The step is a list of passes (layers 0
  to 15, the loop's second pass, layers 16 to 31), which the decode step, the premixes and the
  batched prefill all follow.

## Speculative decoding (Embla 1.1, optional)

`Engine.generateSpeculative(prompt:count:drafter:)` decodes greedily with Embla 1.1's DFlash block drafter
(`Drafter`, `drafter.safetensors` in the model repository). Embla 1 has no drafter. The drafter's layout
comes from the file's config: each layer's target caches (Embla 1.1's reads the loop's second-pass rings of layers 14
and 15, layer 7's cache and layer 16's; `full:<l>` is the cache of l's `kv_sources` owner), the target's anchor state
as an attention-residual source (`pf_src`, `pf_horizon`), an optional block-routed MoE, and a confidence head.

A block: the drafter drafts 7 tokens from the anchor (4-bit weights, every matrix read once for the block's 8
positions; ~2 ms on the iPhone 18 Pro), its confidence head gives each draft the probability that the target accepts
it given the earlier ones, and the target verifies the anchor and the first L drafts as one chunk. L maximises the
block's expected tokens a second, `(1 + Σ_{k≤L} c_1⋯c_k) / (draft + chunk(L + 1))`, from chunk costs the engine
measures on the device at the first generation: a chunk's cost grows with its tokens (each verified token's 8 routed
experts), and its kernels change with its length (up to 4 tokens the shared expert is fused with a sparse down
projection over the chunk's live neurons, beyond as two GEMMs: whichever the calibration timed faster). With no draft
worth a chunk the anchor runs as a decode step, so a block costs at most a draft and a decode step.
`<drafter>.conf.json` refits the head on the target's greedy text (per-position coefficients over its terms,
`embla-bench draftcheck` with `EMBLA_CONF_REFIT`). While the GPU drafts, the CPU encodes the verification tails of the
likeliest lengths, so the chosen one is committed at the decision. The calibration times every chunk length with each
kernel choice (the dense matrices as GEMVs or on simdgroup matrices, the shared expert fused or dense). `EMBLA_SPEC_SCHED=0` verifies all 7 drafts.

iPhone 18 Pro, Embla 1.1 (4-bit), 192 new tokens, thermally nominal, November 2026 (decode 147 tok/s):

| prompt | tau | verified a block | speculative |
|---|---:|---:|---:|
| chat: code | 4.09 | 3.7 | 1.49x |
| chat: math, thinking | 3.92 | 4.1 | 1.45x |
| chat: summarize | 3.20 | 3.2 | 1.38x |
| chat: explain | 2.92 | 2.5 | 1.21x |
| chat in Danish | 2.85 | 1.7 | 1.04x |

All 7 drafts verified instead: 1.07x on the same chat prompts (an 8-token chunk costs ~20.5 ms, three decode steps).

On an M5 Pro it is about as fast as plain decoding (0.99-1.01x on the same prompts): its decode step is twice the
phone's speed, while the verification chunk's fixed costs (dispatches, the CPU between draft and chunk) are not,
so a block needs ~3.5 tokens to break even against ~2.5 on the phone. `embla serve` loads a drafter only with
`--drafter`.

```bash
.build/release/embla-bench spec $M drafter.safetensors prompts/ 192 2      # speculative against plain decoding
.build/release/embla-bench draftcheck $M drafter.safetensors seqs.txt      # teacher-forced tau, the head's calibration
```

## On an iPhone

There is no iPhone app here: the engine builds for iOS 18 or later, and an app of your own links
`EmblaMetal` (or `EmblaBenchKit`, whose `runBench` takes an `embla-bench` command's arguments).
`EMBLA_*` settings come as the app's environment variables; `EMBLA_KERNELS=<dir>` (relative to
the app's Documents) loads `<name>.metal` files from there instead of the built-in ones.

The app owns the model too: it downloads and stores the bundle (config.json, model.safetensors,
engram_table.safetensors, tokenizer.json) where it keeps its data, for example under Application
Support excluded from iCloud backup, and passes that folder to `Engine(modelDirectory:)`.
`ModelStore`, the Hugging Face cache download behind `embla download`, is macOS only: an iOS app
can't write `~/.cache` inside its container.

## Development

```bash
swift build -c release
swift test
M=$(ls -d ~/.cache/huggingface/hub/models--sevren-ai--Embla1-1-4bit/snapshots/*/)   # or Embla1-4bit
.build/release/embla-bench e2e $M 1024 256 5     # a 1024-token prompt + 256 new tokens
.build/release/embla-bench speed $M 256          # decode tok/s
.build/release/embla-bench det $M 64             # the same tokens twice: any logit that differs
.build/release/embla-bench check $M tokens.txt out/   # every step's logits
.build/release/embla-bench cache $M 1024 64      # prefix cache hits against computing from scratch
.build/release/embla-bench mem $M 4096 256       # memory: footprint, peak, and the engine's buffers
EMBLA_KV8=0 .build/release/embla-bench cachediff $M tokens.txt 200   # KV caches: batched prefill vs decode steps
EMBLA_BATCH=0 .build/release/embla-bench cache $M 1024 32   # the same, strict: bit-identical
```

Swift 6 (Xcode 16 or later). The libraries: `EmblaMetal` (the engine), `EmblaChat` (tokenizer,
chat template, server, and on macOS the download) and `EmblaBenchKit` (the bench commands).

## License

MIT (see [LICENSE](LICENSE)). `Sources/EmblaMetal/Kernels/nax.metal` incorporates MLX 0.31.0's
steel NAX tiles and row operations, Copyright Apple Inc., also under MIT. The full Sevren and
Apple copyright and license notices are in `LICENSE`. The model weights have their own license on
Hugging Face and are not covered by this repository's MIT license.
