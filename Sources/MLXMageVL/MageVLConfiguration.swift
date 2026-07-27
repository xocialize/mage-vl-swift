import Foundation
import MLXToolKit

/// Init-time configuration for `MageVLPackage` (C9).
public struct MageVLConfiguration: PackageConfiguration, ModelStorable, WeightSourcing {
    /// Upstream repo. Weights are Apache-2.0 on both layers (verified by raw-file fetch).
    public static let repo = "microsoft/Mage-VL"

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
        visualTokenBudget: Int = 4096,
        frameCount: Int = 16,
        modelsRootDirectory: URL? = nil
    ) {
        self.visualTokenBudget = visualTokenBudget
        self.frameCount = frameCount
        self.modelsRootDirectory = modelsRootDirectory
    }

    // Hand-written so adding a field to a shipped configuration cannot break persisted
    // registrations: a synthesized decoder would make every new key REQUIRED.
    private enum CodingKeys: String, CodingKey {
        case visualTokenBudget, frameCount
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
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
        [
            WeightSource(
                role: "main",
                repo: Self.repo,
                revision: nil,
                matching: [
                    "model-*.safetensors",
                    "model.safetensors.index.json",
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
