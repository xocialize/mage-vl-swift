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

> **The greedy-token row holds on mlx-swift 0.31.6 and is not a stable property** (AB-T-0701,
> 2026-11-29). On mlx-swift 0.33.x, which this package builds on since 0.5.0, the same run leaves
> the reference text at token 30 (int8) and 36 (bf16). That is a near-tie flip, not a regression:
>
> - The logits are bf16, so at these magnitudes (17 to 40) they move in steps of 0.125 to 0.25.
>   At every first differing token, on six images, both quants and four newer stacks, the
>   reference's top two logits are **tied or one step apart** (margin 0.000 or 0.125). About 8 %
>   of all steps are that close, so a 128-token greedy run crosses roughly ten of them.
> - Forced along the 0.31.6 token path, every newer stack picks the same token at 124 to 128 of
>   128 steps, and each miss is at one of those ties. Top-1 logits differ by 0.25 to 0.875
>   against a median margin of 1.75; first-step logits agree to cos ≥ 0.9994.
> - mlx-swift 0.32.3 already flips (int8 at token 30 on this image), and upstream 0.33.0 and the
>   fleet fork's 0.33.1 and 0.33.2 are bit-identical to each other. Against the PyTorch logits
>   (this image only, first step) every stack sits in the same band, cos 0.9977 to 0.9993 and
>   max |Δ| 0.6 to 0.95, ten times further than the stacks are from each other. So 0.31.6
>   matching 48/48 was the ties happening to break PyTorch's way.
>
> What to gate on instead: forced-path argmax agreement and logit distance, not free-running
> token identity. Probe, runs and analysis: `/Volumes/DEV_VOL1/Evidence/mage-vl-drift/`.

The residual on the file-input preprocessing path (max\|Δ\| 1.4e-1, cos 0.9999318) is the
**JPEG decoder** — CoreGraphics vs libjpeg differ by mean 0.56 / max 10 levels. Quantified, not
assumed; `--preprocess-raw` takes the decoder back out of the comparison.

## Measured footprint

M5 Max, Release, **one process per number**, `phys_footprint` read **post-load** for the floor
(`magevl-gate --mem-bench`). Re-measured 2026-09-12 in **bytes** (GB = 10⁹, the unit the manifest
declares and the engine logs in):

| quant | mode | budget | patches | visualTok | floor | peak | activation |
|---|---|---|---|---|---|---|---|
| bf16 | video 16f | 4096 | 16,128 | 4,032 | 9.507 GB | 15.703 GB | 6.196 GB |
| bf16 | video 16f | 8192 | 32,640 | 8,160 | 9.506 GB | 24.715 GB | **15.208 GB** |
| int8 | video 16f | 4096 | 16,128 | 4,032 | 5.372 GB | 11.589 GB | 6.216 GB |
| int8 | video 16f | 8192 | 32,640 | 8,160 | 5.372 GB | 20.609 GB | **15.237 GB** |
| bf16 | image at the cap (2560×1600) | — | 15,484 | 3,871 | 9.506 GB | 13.657 GB | 4.151 GB |
| int8 | image at the cap (2560×1600) | — | 15,484 | 3,871 | 5.372 GB | 9.616 GB | 4.244 GB |

> **The unit changed in v0.4.0.** The table this replaces — and the registry row, and AB-A-0073 —
> quoted the bench's `GB` column, which divides by 1024³. "8.85 / 5.00 / 5.77 / 5.79 / 14.19 GB"
> were GiB, and the resident declarations transcribed from them (9.5e9 / 5.2e9) sat *below* the
> measured floors (9.507e9 / 5.372e9). Every GiB figure re-measured to the hundredth; only the
> unit was wrong. `--mem-bench` now prints a `[MEM-BYTES]` line, and that is the line a declaration
> is written from.

The floor is identical per quant across every mode (three reads each, all within 0.5 MB) — that
stability is the evidence the measurement is sound. Activation is the same on both quants
(6.20 vs 6.22 GB) because **activations do not quantize**; only the resident floor moves.

**The budget is the memory lever, not the frame count.** LLM prefill is quadratic in visual
tokens while vision attention is only linear (windowed over 4-frame groups) — so at a fixed
budget, 32 frames costs slightly *less* than 16 (5.57 vs 5.79 GiB in the July measurement),
because per-frame resolution drops to compensate and yields fewer visual tokens. Raising the
budget is what costs: the same 16-frame clip at `--budget 8192` is 32,640 patches and **15.2 GB**.
A single image is bounded by the processor's `maxPixels` cap instead of the budget (3,906 tokens;
a 2560×1600 frame lands at 3,871) and is *cheaper* per token than video: 4.2 GB at the cap.

### The declaration (contract 1.41.0)

Activation is declared as a **function of `visualTokenBudget`** (`ActivationScaling`, axis
`visualTokens`), beside the scalar rather than instead of it:

- **Quant-keyed**, both quants: the chord from (0, 0) through the measured ceiling —
  `16.0e9 / 8192` bytes per token, ceiling **8192**, scalar 16.0 GB *at* the ceiling (5 % over the
  15.24 GB measured; prefill is convex in tokens, so the chord sits above every measured point
  below it, which the suite pins against the receipts above).
- **Lane**, derived from the configuration (`FootprintConfigured`): budgets up to 4096 keep the
  reserve they have always had — 6.5 GB at the shipped default (4.6 % over the 6.22 GB measured) —
  and budgets above it take the measured chord's value, with the lane's ceiling equal to the
  budget, so FIT-2 holds for *every* budget rather than only at the two measured points. The lane
  covers `max(budget, 3906)` so a budget below the image cap cannot under-reserve an image
  request. The resident hint is the configured quant's floor (9.7 / 5.5 GB), which also stops the
  governor's largest-that-fits fallback from charging an int8 registration bf16's floor.
- **Quant** (`QuantConfigured`, since 0.5.0): the configuration reports its checkpoint as the
  engine's `Quant` (`int8` → `.int8`, `bf16` → `.bf16`), so `ResolvedLane(manifest:configuration:)`
  names the lane's own footprint row. Before 0.5.0 the int8 lane resolved with `quant: nil` and
  `footprintQuant: "bf16"`, with the int8 bytes. The bytes are unchanged; they come from the hints.
  **Source change in 0.5.0:** `configuration.quant` is now the engine's `Quant`; the package's
  own `MageVLQuant` is `configuration.checkpoint`. `MageVLConfiguration(quant: .int8)`,
  `configuration.quant.rawValue` and the persisted `quant` key are unchanged.
- **Workload** (`WorkloadDeclaring`): the budget *is* the workload for every request on both
  surfaces. A configuration registered above **8192** has every run refused by the engine *before
  load* with `EngineError.workloadExceedsDeclaredCeiling` — the engine clamps; the package never
  silently lowers the budget. Widening the envelope means measuring it, in `MageVLFootprint`.

`FootprintConformance` (FIT-1/2/3) runs in the suite for the default and for nine budgets on both
quants; the refusal is exercised through a real `MLXServeEngine` with nothing loaded.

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

`visualTokenBudget` is measured up to 8192. Register above that and every `run()` throws
`EngineError.workloadExceedsDeclaredCeiling(package:axis: .visualTokens, requested:ceiling: 8192)`
before any weight is read; `engine.machineFitAdvisory(.videoAnalysis, workload:)` answers the
fit question for a budget you are considering.

## Gates

```bash
swift test --build-system swiftbuild            # 30 offline: positions · manifest · CAN · INF · MAT · FIT · lane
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
