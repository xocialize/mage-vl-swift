import Foundation
import MLXToolKit

/// Which checkpoint to serve. QUANT-KEYED: the quant selects the repo, per the fleet's
/// quant-variant WeightSourcing pattern.
public enum MageVLQuant: String, Codable, Sendable, CaseIterable {
    /// The upstream checkpoint, unmodified. 8.85 GB resident floor, 54.9 tok/s (image, M5 Max).
    case bf16
    /// mlx_vlm.convert affine int8 g64 (LM only; vision tower stays bf16). 5.00 GB floor,
    /// 88.3 tok/s, greedy tokens byte-identical to bf16 AND to the PyTorch reference (48/48).
    case int8

    public var repo: String {
        // 🚨 Weight-durability rule (mlx-porting skill, Step 8): a shipped WeightSource never
        // points at a third-party namespace. `xocialize/Mage-VL` is a verbatim mirror of
        // `microsoft/Mage-VL` (revision pinned in its card) — the upstream org relocated its
        // whole Mage-Flow family without redirects on 2026-08-03 and every referencing
        // consumer broke; this repo is the insurance against a repeat. int8 lives on
        // mlx-community, which is the fleet's accepted common namespace.
        switch self {
        case .bf16: return "xocialize/Mage-VL"
        case .int8: return "mlx-community/Mage-VL-8bit"
        }
    }

    /// The same checkpoint in the engine's vocabulary — the `Quant` each `QuantFootprint` on the
    /// manifest is keyed by.
    public var engineQuant: Quant {
        switch self {
        case .bf16: return .bf16
        case .int8: return .int8
        }
    }
}

/// Init-time configuration for `MageVLPackage` (C9).
public struct MageVLConfiguration: PackageConfiguration, ModelStorable, WeightSourcing {
    /// The TRUE upstream — feeds `Provenance.sourceRepo`, so it stays `microsoft/*` even though
    /// the served bf16 source is the `xocialize/Mage-VL` mirror. Provenance records identity;
    /// `quant.repo` records where bytes come from. Conflating them is how a mirror silently
    /// launders its origin.
    public static let repo = "microsoft/Mage-VL"

    /// The checkpoint to serve, in the package's own terms (it selects the repo and the shard
    /// layout). Named `quant` through 0.4.x; the initializer label and the persisted key still
    /// are. `quant` is now the same choice as the engine's `Quant` (`QuantConfigured`, below).
    public var checkpoint: MageVLQuant

    /// Visual token budget for the video path. Upstream's own recipe is 4096 *post-merge* tokens
    /// for a 64-frame clip at 256px — i.e. 16384 patches folded 2x2. Kept configurable because
    /// it is the lever that trades tokens for temporal coverage.
    public var visualTokenBudget: Int
    /// Frames sampled from a video before selection. Uniform sampling for now; the codec-free
    /// importance selector (SEA-RAFT + AVFoundation) lands as a mode once it is validated
    /// downstream — Stage 0 measured its agreement with the codec but not its effect on answers.
    ///
    /// ⚠️ **16, not 32.** Measurement changed this default. At a 960x540-class clip each frame is
    /// ~2040 patches, so 32 frames is 65,280 patches / 16,620 prompt tokens — **4x the model's own
    /// trained 4096-token budget**, and a measured **52 GB** peak that is inadmissible on most
    /// machines. 16 frames peaks at 23 GB. The real fix is to derive the frame count from
    /// `visualTokenBudget` and the clip's resolution rather than fixing it; until then this
    /// default errs toward admissible.
    public var frameCount: Int
    /// Where weights are materialized. Set by the engine from its `ModelStore`; `nil` → the
    /// default cache. Excluded from `Codable`.
    public var modelsRootDirectory: URL?

    public init(
        quant: MageVLQuant = .bf16,
        visualTokenBudget: Int = 4096,
        frameCount: Int = 16,
        modelsRootDirectory: URL? = nil
    ) {
        self.checkpoint = quant
        self.visualTokenBudget = visualTokenBudget
        self.frameCount = frameCount
        self.modelsRootDirectory = modelsRootDirectory
    }

    // Hand-written so adding a field to a shipped configuration cannot break persisted
    // registrations: a synthesized decoder would make every new key REQUIRED.
    private enum CodingKeys: String, CodingKey {
        // The key stays `quant`: persisted registrations written by 0.4.x decode unchanged.
        case checkpoint = "quant"
        case visualTokenBudget, frameCount
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        checkpoint = try c.decodeIfPresent(MageVLQuant.self, forKey: .checkpoint) ?? .bf16
        visualTokenBudget = try c.decodeIfPresent(Int.self, forKey: .visualTokenBudget) ?? 4096
        frameCount = try c.decodeIfPresent(Int.self, forKey: .frameCount) ?? 16
        modelsRootDirectory = nil
    }

    // MARK: - WeightSourcing (MAT gate)

    /// Everything a fresh machine needs. ONE source: Mage-VL ships weights, config, tokenizer and
    /// chat template in a single repo.
    ///
    /// The globs deliberately EXCLUDE what this package does not load:
    ///   * `neural_codec/*` — the DCVC-RT CUDA runtime (`.cu` kernels, a hand-rolled C++ rANS
    ///     coder). Not portable to Metal, and the codec-free design does not use it.
    ///   * `streammind_gate.safetensors` — 1.07 GB for the Tier-3 streaming gate, which needs a
    ///     Mamba/selective-scan primitive that does not exist in MLX-Swift yet.
    /// Together that is ~1.3 GB a first run would otherwise download and never open.
    public var weightSources: [WeightSource] {
        // Quant-keyed: repo AND shard layout follow the quant. The hub ships sharded
        // `model-*.safetensors` + an index; the mlx_vlm.convert artifact ships one
        // `model.safetensors` and no index. A glob for a file the repo does not have would
        // read as a never-satisfiable source under the MS-2 probe.
        let shardGlobs: [String]
        switch checkpoint {
        case .bf16: shardGlobs = ["model-*.safetensors", "model.safetensors.index.json"]
        case .int8: shardGlobs = ["model.safetensors"]
        }
        return [
            WeightSource(
                role: "main",
                repo: checkpoint.repo,
                revision: nil,
                matching: shardGlobs + [
                    "config.json",
                    "generation_config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "vocab.json",
                    "merges.txt",
                    "added_tokens.json",
                    "special_tokens_map.json",
                    "preprocessor_config.json",
                    "chat_template.jinja",
                ])
        ]
    }
}

// MARK: - The activation axis (contract 1.41.0, AB-A-0073)

extension MageVLConfiguration {
    /// The visual tokens ONE request can spend under this configuration — the workload in the
    /// units of the declared axis. The video path is bounded by `visualTokenBudget`
    /// (`budgeted(tokenBudget:frames:)` derives per-frame resolution from it); the image path is
    /// bounded by the processor's `maxPixels` cap and ignores the budget entirely. The lane is
    /// sized for whichever is larger, so a budget below the image cap cannot under-reserve an
    /// image request. At the shipped default (4096 > 3,906) this IS the budget.
    public var declaredVisualTokens: Int {
        max(visualTokenBudget, MageVLFootprint.imageTokenCap)
    }
}

extension MageVLConfiguration: FootprintConfigured {
    /// The configured checkpoint's floor. A hint wins over the quant-keyed footprint, so this is
    /// what the governor charges; the `QuantConfigured` conformance below names the same
    /// checkpoint's footprint row, so the bytes and the label agree.
    public var residentBytesHint: UInt64? {
        MageVLFootprint.residentBytes(for: checkpoint)
    }

    /// The lane reserve, derived from the budget: 6.5 GB at the shipped 4096, the measured chord's
    /// value at any budget up to 8192, and the 8192 figure above it (where nothing runs).
    public var peakActivationBytesHint: UInt64? {
        MageVLFootprint.lane(tokens: declaredVisualTokens).reserveBytes
    }

    /// The lane's declaration, paired with the reserve above so FIT-2 holds for this budget.
    public var activationScalingHint: ActivationScaling? {
        MageVLFootprint.lane(tokens: declaredVisualTokens).scaling
    }
}

// MARK: - The engine's quant (AB-A-0219)

extension MageVLConfiguration: QuantConfigured {
    /// The configured checkpoint as the engine's `Quant`, so a resolved lane names its own
    /// footprint row (`ResolvedLane.quant` / `.footprintQuant` say int8 for the int8 lane) instead
    /// of falling back to largest-that-fits and labelling every lane bf16. The bytes do not move:
    /// they come from the `FootprintConfigured` hints either way.
    ///
    /// Through 0.4.x `quant` was the stored `MageVLQuant`, which is why the configuration could
    /// not conform: a type has one property of a name. That value is `checkpoint` now.
    /// `MageVLConfiguration(quant: .int8)` and `configuration.quant.rawValue` read as before.
    public var quant: Quant { checkpoint.engineQuant }
}

extension MageVLConfiguration: WorkloadDeclaring {
    /// The budget IS the workload, for every request on both surfaces: it is configuration, not a
    /// request field, so every run under this registration spends the same tokens. A configuration
    /// registered above the measured 8192 ceiling therefore has every run refused by the engine
    /// BEFORE load (`EngineError.workloadExceedsDeclaredCeiling`) — the "clamp" half of the
    /// registry's open item, done by the engine rather than by the package silently lowering the
    /// budget. Never `nil`: there is no request this configuration cannot cost.
    public func workloadUnits(for request: any CapabilityRequest) -> Double? {
        Double(declaredVisualTokens)
    }
}
