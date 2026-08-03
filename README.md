# mage-vl-swift

[**Mage-VL**](https://huggingface.co/microsoft/Mage-VL) (microsoft, Apache-2.0) — a 4B
codec-native multimodal model — on Apple Silicon via MLX-Swift, serving **both**
`imageAnalysis` and `videoAnalysis` from one MLXEngine package.

`videoAnalysis` already existed in the engine's capability contract with **no provider**; this is
the first.

## Products

| Product | What |
|---|---|
| `MageVLMLX` | Engine-agnostic Swift/MLX core — Mage-ViT tower, Qwen3-4B decoder, processor, sampler. No `MLXToolKit` dependency; usable standalone. |
| `MLXMageVL` | The `ModelPackage` over that core. |
| `magevl-gate` | CLI gates. Live/GPU work lives here, **not** XCTest. |

## Parity

Three-way, on the model's own `examples/dog.jpg`:

**PyTorch reference → MLX-Python → MLX-Swift, greedy 48/48 tokens identical.**

| gate | result |
|---|---|
| Vision tower vs PyTorch (CPU stream, fp32) | rel ≤ 4.0e-5, cos 1.00000000 across 4 grids incl. t=0–63 |
| Weight key set | 696 ↔ 696, 0 missing, 0 unused |
| Vision seam | 2048 replaced ≡ 2048 image-token positions, exact |
| Preprocessing vs `AutoProcessor` | max\|Δ\| **2.4e-7** on identical decoded pixels |
| e2e greedy tokens | **48/48 identical** |

The residual on the file-input preprocessing path (max\|Δ\| 1.4e-1, cos 0.9999318) is the
**JPEG decoder** — CoreGraphics vs libjpeg differ by mean 0.56 / max 10 levels. Quantified, not
assumed; `--preprocess-raw` takes the decoder back out of the comparison.

## Measured footprint

M5 Max, Release, one process per number, floor read **post-load**, at the shipped defaults
(`visualTokenBudget` 4096, `frameCount` 16):

| quant | mode | patches | visualTok | floor | peak | activation | decode |
|---|---|---|---|---|---|---|---|
| bf16 | image | 8,192 | 2,048 | 8.85 GB | 11.70 GB | 2.85 GB | 51.2 tok/s |
| bf16 | video 16f | 16,128 | 4,032 | 8.85 GB | 14.63 GB | 5.77 GB | 50.2 tok/s |
| int8 | image | 8,192 | 2,048 | 5.00 GB | 8.01 GB | 3.00 GB | 85.7 tok/s |
| int8 | video 16f | 16,128 | 4,032 | 5.00 GB | 10.80 GB | 5.79 GB | 80.0 tok/s |
| int8 | video 32f | 15,360 | 3,840 | 5.00 GB | 10.58 GB | 5.57 GB | 82.7 tok/s |

The floor is identical per quant across every mode — that stability is the evidence the
measurement is sound. Activation is the same on both quants (5.77 vs 5.79) because **activations
do not quantize**; only the resident floor moves.

**The budget is the memory lever, not the frame count.** LLM prefill is quadratic in visual
tokens while vision attention is only linear (windowed over 4-frame groups) — so at a fixed
budget, 32 frames costs slightly *less* than 16 (5.57 vs 5.79 GB), because per-frame resolution
drops to compensate and yields fewer visual tokens. Raising the budget is what costs: the same
16-frame clip at `--budget 8192` is 32,640 patches and a measured **14.19 GB**.

> **These numbers changed in v0.3.0.** Through v0.2.0 this table read 14.16 GB for video 16f, and
> the manifest declared 14.5 GB of activation. That figure was measured honestly — at 32,640
> patches, *before* video resolution was derived from `visualTokenBudget` — and was simply never
> re-measured when the default changed. The `--mem-bench` harness had also drifted from the
> package: it called `preprocessFrames` directly while `run()` called `.budgeted(...)` first, so it
> kept reproducing the pre-budget number. Both are fixed. Any change to how much work a request
> does invalidates a declared footprint.

Sanity check on that derivation: budget 4096 over 64 frames yields 256×256 per frame — exactly
the "64 frames at resolution 256, 4096-token budget" the Mage-ViT card describes.

## Three upstream behaviours reproduced deliberately

Each looks like a bug; each is in the trained weights, and all three are confirmed correct by
parity. **Do not "fix" them.**

1. `rotateHalfInterleaved` — `(x1,x2,x3,x4) → (-x2,x1,-x4,x3)`, not split-half.
2. The rope table is `concat([freqs, freqs])`, so under an interleaved rotation lanes 2i and 2i+1
   carry *different* frequencies. Textbook RoPE pairs equal ones.
3. The tap is `hidden_states[-1]` although upstream's comment says "second-to-last".

## Usage

```swift
let engine = MLXServeEngine()
try await engine.register(MageVLPackage.registration, configuration: MageVLConfiguration())

let img = try await engine.run(
    ImageAnalysisRequest(image: image, prompt: "What is happening here?")) as! ImageAnalysisResponse

let vid = try await engine.run(
    VideoAnalysisRequest(video: video, prompt: "Describe this video.")) as! VideoAnalysisResponse
```

## Gates

```bash
swift test                                      # 17 offline: positions · manifest · CAN · INF · MAT
swift run -c release magevl-gate --answer <modelDir> <image.jpg>
swift run -c release magevl-gate --answer-video <modelDir> <clip.mp4> --frames 16 --budget 4096
swift run -c release magevl-gate --mem-bench <modelDir> <media>     # one process per number
swift run -c release magevl-gate --preprocess <image.jpg> out.f32   # vs AutoProcessor
```

## Not implemented

**Tier 3 — proactive streaming.** `streammind_gate.safetensors` is PreNet → a `mamba_ssm` block →
PostNet → a 4-layer Qwen3 classifier. Selective-scan does not exist in MLX-Swift; it is the one
genuinely missing primitive. The weight globs exclude that file and the DCVC CUDA runtime — ~1.3 GB
a first run would otherwise fetch and never open.

**Codec-native frame selection.** Mage-VL's differentiator. A codec-free substitute (SEA-RAFT +
AVFoundation, no ffmpeg) was measured against the codec across a 10-clip corpus: +0.037 mean
selection IoU over a persistence baseline, 9/10 clips. That is agreement with the codec, **not**
an effect on answers — which was unmeasurable until this package existed. It lands as a mode once
that question is settled on answers.

## Licence & weight sourcing

Port code Apache-2.0. Weights Apache-2.0 (upstream `microsoft/Mage-VL`) — both layers verified by
raw-file fetch, not from a badge.

The bf16 `WeightSource` serves **`xocialize/Mage-VL`**, a verbatim revision-pinned mirror of the
upstream repo (fleet weight-durability rule: shipped sources never point at a third-party
namespace — the upstream org relocated its Mage-Flow family without redirects and broke every
referencing consumer). int8 serves `mlx-community/Mage-VL-8bit`.
