import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum MageVLError: Error, CustomStringConvertible {
    case weightsNotFound(URL)
    case imageTokenCountMismatch(expected: Int, found: Int)
    case unsupportedQuantization(String)

    public var description: String {
        switch self {
        case .weightsNotFound(let u): "Mage-VL weights not found at \(u.path)"
        case .imageTokenCountMismatch(let e, let f):
            "vision produced \(e) tokens but the prompt has \(f) image-token slots"
        case .unsupportedQuantization(let mode):
            "Mage-VL: quantization mode \(mode) is not supported (affine only)"
        }
    }
}

/// Mage-VL: Mage-ViT tower + stock Qwen3-4B decoder.
public final class MageVL: Module {
    @ModuleInfo(key: "vision_tower") public var visionTower: MageViT
    @ModuleInfo(key: "language_model") public var languageModel: Qwen3Decoder
    @ModuleInfo(key: "lm_head") public var lmHead: Linear?

    public let config: MageVLConfig

    public init(_ config: MageVLConfig) {
        self.config = config
        _visionTower.wrappedValue = MageViT(config.visionConfig)
        _languageModel.wrappedValue = Qwen3Decoder(config.textConfig)
        if !config.textConfig.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(
                config.textConfig.hiddenSize, config.textConfig.vocabSize, bias: false)
        }
        super.init()
    }

    /// Text embeddings with vision features scattered onto the image-token slots.
    ///
    /// The Python port's e2e gate verified this seam replaces EXACTLY the image-token positions
    /// (2048/2048 on `dog.jpg`). The count check below turns the silent version of that failure —
    /// a fluent, confidently wrong answer — into an error.
    public func inputEmbeddings(
        inputIds: MLXArray,
        pixelValues: MLXArray?,
        grid: [(t: Int, h: Int, w: Int)]
    ) throws -> MLXArray {
        let textEmbeds = languageModel.embedTokens(inputIds)
        guard let pixelValues, !grid.isEmpty else { return textEmbeds }

        let positions = PatchPositions.forGrid(grid, spatialMergeSize: config.visionConfig.spatialMergeSize)
        let features = visionTower(
            pixelValues: pixelValues.asType(textEmbeds.dtype),
            patchPositions: positions,
            grid: grid
        )

        let ids = inputIds.asArray(Int32.self)
        let imageToken = Int32(config.imageTokenId)
        let videoToken = Int32(config.videoTokenId)
        var slots: [Int32] = []
        for (i, id) in ids.enumerated() where id == imageToken || id == videoToken {
            slots.append(Int32(i))
        }

        let produced = features.dim(0)
        guard produced == slots.count else {
            throw MageVLError.imageTokenCountMismatch(expected: produced, found: slots.count)
        }

        let flatIndex = MLXArray(slots, [slots.count])
        var merged = textEmbeds.reshaped([-1, textEmbeds.dim(-1)])
        merged[flatIndex] = features.asType(textEmbeds.dtype)
        return merged.reshaped(textEmbeds.shape)
    }

    public func callAsFunction(
        inputIds: MLXArray,
        pixelValues: MLXArray? = nil,
        grid: [(t: Int, h: Int, w: Int)] = [],
        cache: [KVCache]? = nil
    ) throws -> MLXArray {
        let embeds = try inputEmbeddings(inputIds: inputIds, pixelValues: pixelValues, grid: grid)
        let hidden = languageModel(inputEmbeddings: embeds, cache: cache)
        if let lmHead { return lmHead(hidden) }
        return languageModel.embedTokens.asLinear(hidden)
    }

    /// Continue from a cache with token ids only — the per-step path during generation.
    public func step(_ token: MLXArray, cache: [KVCache]) -> MLXArray {
        let hidden = languageModel(inputEmbeddings: languageModel.embedTokens(token), cache: cache)
        if let lmHead { return lmHead(hidden) }
        return languageModel.embedTokens.asLinear(hidden)
    }

    public func newCache() -> [KVCache] {
        (0 ..< config.textConfig.numHiddenLayers).map { _ in KVCacheSimple() }
    }

    /// Remap the hub's key namespace and fix the conv layout.
    ///
    /// Two source namespaces are accepted:
    ///   * the HUB checkpoint (microsoft/Mage-VL):
    ///       model.language_model.*  -> language_model.*
    ///       model.visual.*          -> vision_tower.*
    ///       lm_head.*               -> lm_head.*
    ///   * an `mlx_vlm.convert` artifact (e.g. the int8 repo), which saves the PYTHON port's
    ///     module tree — its LanguageModel nests the stack as `.model` and owns lm_head:
    ///       language_model.model.*  -> language_model.*
    ///       language_model.lm_head.* -> lm_head.*
    ///       vision_tower.*           -> vision_tower.*  (already aligned)
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (key, value) in weights {
            var k = key
            if k.hasPrefix("model.language_model.") {
                k = "language_model." + String(k.dropFirst("model.language_model.".count))
            } else if k.hasPrefix("model.visual.") {
                k = "vision_tower." + String(k.dropFirst("model.visual.".count))
            } else if k.hasPrefix("language_model.model.") {
                k = "language_model." + String(k.dropFirst("language_model.model.".count))
            } else if k.hasPrefix("language_model.lm_head.") {
                k = "lm_head." + String(k.dropFirst("language_model.lm_head.".count))
            }
            var v = value
            // PyTorch Conv2d (O, I, kH, kW) -> MLX (O, kH, kW, I). Guarded on the input-channel
            // axis so re-sanitising already-converted weights is a no-op.
            if k.hasSuffix("patch_embedding.weight"), v.ndim == 4,
               v.dim(1) == config.visionConfig.numChannels {
                v = v.transposed(0, 2, 3, 1)
            }
            out[k] = v
        }
        return out
    }

    /// The ONE load choke point (C14). Inference mode is set here, not at call sites: this type
    /// is a public library product, so `MageVL(config)` + `loadWeights(from:)` is a supported
    /// path that must not leave the model in training mode. Fixing it per-call-site is the
    /// fix-by-repetition pattern where a later fifth site is silently wrong.
    public func loadWeights(from directory: URL) throws {
        let shards = try FileManager.default
            .contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            // Both layouts: the hub ships sharded `model-0000N-of-0000M.safetensors`; an
            // mlx_vlm.convert artifact ships a single `model.safetensors`.
            .filter { $0.lastPathComponent.hasPrefix("model") && $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !shards.isEmpty else { throw MageVLError.weightsNotFound(directory) }

        var raw: [String: MLXArray] = [:]
        for shard in shards {
            for (k, v) in try MLX.loadArrays(url: shard) { raw[k] = v }
        }
        let weights = sanitize(weights: raw)

        // Quantized checkpoint support (mlx_vlm.convert artifacts). Presence of `.scales`
        // siblings is the ground truth for WHICH layers were quantized — the int8 artifact
        // quantizes the LM (embed_tokens, all attention/MLP linears, lm_head) and leaves the
        // vision tower bf16, and the predicate reproduces that split without hard-coding it.
        // Structure must change BEFORE update(parameters:): a plain Linear has no `scales`
        // parameter, so verify: [.all] against quantized weights would otherwise fail.
        if let quant = config.quantization {
            guard quant.mode == "affine" else {
                throw MageVLError.unsupportedQuantization(quant.mode)
            }
            quantize(model: self, groupSize: quant.groupSize, bits: quant.bits, mode: .affine) {
                path, module in
                weights["\(path).scales"] != nil
            }
        }

        try update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        train(false)
        eval(self)
    }
}
