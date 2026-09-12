import Foundation
import MageVLMLX
import MLXToolKit

/// Mage-VL's activation envelope as a FUNCTION of visual tokens (contract 1.41.0, AB-D-0075 /
/// AB-A-0073) — the one place the numbers behind the manifest's `activationScaling` and the
/// configuration's lane hints live, so the two can never disagree.
///
/// Activation is LLM prefill, QUADRATIC in visual tokens (vision attention is only linear,
/// windowed over 4-frame groups), so the measured curve is convex and rule 1 of
/// `ActivationScaling` applies: declare the CHORD from `(0, 0)` through the ceiling point. It
/// sits on or above every measured point below the ceiling (over-projecting between them, the
/// safe direction); a tangent at the low end would sit below them.
///
/// Every figure is `phys_footprint` peak − post-load floor, M5 Max, Release, ONE PROCESS PER
/// NUMBER (`magevl-gate --mem-bench`), and is declared in BYTES. The gate's historical `GB`
/// column is GiB (`Footprint.gb` divides by 1024³); the `[MEM-BYTES]` line is what a declaration
/// is written from.
public enum MageVLFootprint {

    // MARK: Resident floors (per quant — the only thing quantization moves)

    /// Post-load `phys_footprint` floor, declared ~2 % over the measured bytes. Re-measured
    /// 2026-09-12, three processes per quant, every read within 0.35 MB of the others:
    /// bf16 9,506,561,416 B (the "8.85 GB" of the row — GiB), int8 5,372,416,488 B ("5.00 GB").
    /// Through v0.3.1 these were declared 9.5e9 / 5.2e9 — the GiB figures transcribed as decimal —
    /// so both sat BELOW the measured floor (by 0.07 % and 3.2 %).
    public static func residentBytes(for quant: MageVLQuant) -> UInt64 {
        switch quant {
        case .bf16: return 9_700_000_000
        case .int8: return 5_500_000_000
        }
    }

    // MARK: The measured envelope

    /// The largest budget the package has been MEASURED at — and therefore the ceiling the engine
    /// enforces (`ActivationScaling` rule 2). Widening it means measuring it, in the same change.
    public static let measuredCeilingTokens = 8192

    /// Activation at the ceiling: budget 8192, 16 frames of a 960×540 clip, 32,640 patches /
    /// 8,160 visual tokens. Re-measured 2026-09-12: bf16 15,208,349,960 B ("14.16 GB" — GiB),
    /// int8 15,237,497,360 B ("14.19 GB"); activations do not quantize. Declared 5 % over the
    /// larger — the same margin class the default lane has always carried (6.5e9 over 6.22e9).
    /// NOT the 14.19e9 the registry row and AB-A-0073 quote: that figure is the GiB column read
    /// as decimal, 1.05e9 below what was actually measured.
    public static let activationBytesAtCeiling: UInt64 = 16_000_000_000

    /// The shipped default budget and the reserve it has always declared: 6.5e9 over a measured
    /// 6,195,970,648 B (bf16, "5.77 GB") / 6,216,237,776 B (int8, "5.79 GB") at 4,032 visual
    /// tokens, re-confirmed 2026-09-12 — 4.6 % headroom.
    public static let defaultTokens = 4096
    public static let activationBytesAtDefault: UInt64 = 6_500_000_000

    /// The visual tokens the IMAGE path can spend — which `visualTokenBudget` does NOT govern.
    /// `run()` preprocesses an image with the stock `MageVLImageProcessor`, whose `maxPixels` cap
    /// bounds a single image at `maxPixels / (patch · merge)²` tokens (3,906 at the defaults; the
    /// measured `dog.jpg` case is 2,048 because the image itself is small). A lane sized only from
    /// a budget below this would under-reserve every large-image request, so the lane covers
    /// `max(budget, imageTokenCap)`. Measured at the cap 2026-09-12 (2560×1600 → 15,484 patches /
    /// 3,871 tokens): 4,150,641,264 B bf16, 4,243,538,256 B int8 — the single-frame path is
    /// CHEAPER per token than the video path, and the default chord (6.14e9 at 3,871) covers it.
    /// Derived from the processor the package actually constructs, not restated, so a cap change
    /// moves the declaration with it.
    public static let imageTokenCap: Int = {
        let p = MageVLImageProcessor()
        let pixelsPerToken = p.patchSize * p.mergeSize * p.patchSize * p.mergeSize
        return p.maxPixels / pixelsPerToken
    }()

    // MARK: The declarations

    /// The quant-keyed declaration on every `QuantFootprint`: the chord from `(0, 0)` through the
    /// measured ceiling point. FIT-2 requires the quant-keyed scalar to cover the model AT the
    /// ceiling, so the scalar beside it is `activationBytesAtCeiling`, not the default lane's.
    public static let measuredChord = ActivationScaling(
        axis: .visualTokens, baseBytes: 0,
        bytesPerUnit: Double(activationBytesAtCeiling) / Double(measuredCeilingTokens),
        measuredCeiling: Double(measuredCeilingTokens))

    /// The shipped default's own chord: `(0, 0)` through `(4096, 6.5e9)`. One chord across the
    /// whole convex curve would reserve 8.0e9 at 4096 — 1.5 GB over the 6.5e9 that admits today
    /// on 16 GB machines, none of it measured — so budgets up to the default keep exactly the
    /// reserve they have always had, and the steeper measured chord takes over above it.
    public static let defaultChord = ActivationScaling(
        axis: .visualTokens, baseBytes: 0,
        bytesPerUnit: Double(activationBytesAtDefault) / Double(defaultTokens),
        measuredCeiling: Double(defaultTokens))

    /// The LANE pair a configuration declares through `FootprintConfigured` for `tokens` visual
    /// tokens per request — the registry's "derive the declaration from the budget".
    ///
    /// The lane's ceiling is the lane's cap: every request under a Mage-VL configuration spends
    /// exactly `tokens`, so the ceiling is `tokens` itself (up to the measured 8192) and the
    /// reserve is the chord evaluated there. That is what keeps FIT-2 true for EVERY budget, not
    /// only at 4096 and 8192: a fixed ceiling with a reserve read off a lower budget would leave
    /// the reserve below the model at the ceiling. Above 8192 the ceiling stays at 8192 — the
    /// engine refuses every run before load — and the reserve is the largest MEASURED figure,
    /// never an extrapolation.
    public static func lane(tokens: Int) -> (scaling: ActivationScaling, reserveBytes: UInt64) {
        let tokens = max(1, tokens)
        let chord = tokens <= defaultTokens ? defaultChord : measuredChord
        let scaling = ActivationScaling(
            axis: .visualTokens, baseBytes: 0, bytesPerUnit: chord.bytesPerUnit,
            measuredCeiling: Double(min(tokens, measuredCeilingTokens)))
        return (scaling, scaling.bytesAtCeiling)
    }
}
