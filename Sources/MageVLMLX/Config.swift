import Foundation

/// Mage-VL configuration, decoded from the hub's `config.json`.
///
/// Mirrors `mlx_vlm/models/mage_vl/config.py` field-for-field so the two ports stay diffable.
public struct MageVLConfig: Codable, Sendable {

    /// Stock Qwen3-4B-Instruct-2507.
    public struct TextConfiguration: Codable, Sendable {
        public var hiddenSize: Int = 2560
        public var numHiddenLayers: Int = 36
        public var intermediateSize: Int = 9728
        public var numAttentionHeads: Int = 32
        public var numKeyValueHeads: Int = 8
        public var headDim: Int = 128
        public var rmsNormEps: Float = 1e-6
        public var vocabSize: Int = 151936
        public var maxPositionEmbeddings: Int = 262144
        public var ropeTheta: Float = 5_000_000
        public var tieWordEmbeddings: Bool = false

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case numHiddenLayers = "num_hidden_layers"
            case intermediateSize = "intermediate_size"
            case numAttentionHeads = "num_attention_heads"
            case numKeyValueHeads = "num_key_value_heads"
            case headDim = "head_dim"
            case rmsNormEps = "rms_norm_eps"
            case vocabSize = "vocab_size"
            case maxPositionEmbeddings = "max_position_embeddings"
            case ropeTheta = "rope_theta"
            case tieWordEmbeddings = "tie_word_embeddings"
            case ropeParameters = "rope_parameters"
        }

        /// transformers 5.x nests rope under `rope_parameters`; Mage-VL's config.json uses that
        /// form. Flattening it here is load-bearing — silently inheriting the 5e6 default would
        /// parity-pass at short sequence lengths and diverge at long ones.
        struct RopeParameters: Codable, Sendable {
            var ropeTheta: Float?
            var ropeType: String?
            enum CodingKeys: String, CodingKey {
                case ropeTheta = "rope_theta"
                case ropeType = "rope_type"
            }
        }

        public init() {}

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? hiddenSize
            numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? numHiddenLayers
            intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? intermediateSize
            numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? numAttentionHeads
            numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? numKeyValueHeads
            headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? headDim
            rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? rmsNormEps
            vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? vocabSize
            maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings)
                ?? maxPositionEmbeddings
            tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? tieWordEmbeddings

            if let flat = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) {
                ropeTheta = flat
            }
            if let nested = try c.decodeIfPresent(RopeParameters.self, forKey: .ropeParameters),
               let theta = nested.ropeTheta {
                ropeTheta = theta
            }
        }

        /// Hand-written: `ropeParameters` is a CodingKey with no stored property (it is
        /// flattened into `ropeTheta` on decode), which blocks the synthesized encoder.
        /// Round-trips to the FLAT form — re-decoding what we emit yields the same config.
        public func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(hiddenSize, forKey: .hiddenSize)
            try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
            try c.encode(intermediateSize, forKey: .intermediateSize)
            try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
            try c.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
            try c.encode(headDim, forKey: .headDim)
            try c.encode(rmsNormEps, forKey: .rmsNormEps)
            try c.encode(vocabSize, forKey: .vocabSize)
            try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
            try c.encode(ropeTheta, forKey: .ropeTheta)
            try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        }
    }

    /// Mage-ViT — 24-layer pre-norm ViT with a 4:6:6 split 3D RoPE.
    public struct VisionConfiguration: Codable, Sendable {
        public var hiddenSize: Int = 1024
        public var numHiddenLayers: Int = 24
        public var numAttentionHeads: Int = 16
        public var intermediateSize: Int = 4096
        public var patchSize: Int = 16
        public var numChannels: Int = 3
        public var layerNormEps: Float = 1e-6
        public var layerNormType: String = "layer_norm"
        public var ropeTheta: Float = 10000
        public var spatialMergeSize: Int = 2
        public var outHiddenSize: Int = 2560
        /// Attention is block-diagonal over groups of this many frames. For a single image
        /// (t = 1) it collapses to one block, i.e. plain full attention.
        public var frameWindowsSize: Int = 4
        /// False in the VLM — the Siglip2 pooling head exists only in standalone Mage-ViT.
        /// Confirmed from the checkpoint: there is no `layernorm_post` or `head` tensor.
        public var useHead: Bool = false
        public var maxPositionEmbeddings: Int = 8192
        /// False in the VLM — confirmed from the checkpoint: the merger carries exactly 6
        /// tensors (ln_q w/b + mlp.0 w/b + mlp.2 w/b), so there are no `pos_emb_h/w`.
        public var usePatchPositionEncoding: Bool = false

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case intermediateSize = "intermediate_size"
            case patchSize = "patch_size"
            case numChannels = "num_channels"
            case layerNormEps = "layer_norm_eps"
            case layerNormType = "layer_norm_type"
            case ropeTheta = "rope_theta"
            case spatialMergeSize = "spatial_merge_size"
            case outHiddenSize = "out_hidden_size"
            case frameWindowsSize = "frame_windows_size"
            case useHead = "use_head"
            case maxPositionEmbeddings = "max_position_embeddings"
            case usePatchPositionEncoding = "use_patch_position_encoding"
        }

        public init() {}

        /// Hand-written because **Swift's synthesized `Decodable` ignores property defaults** —
        /// a missing key throws even when the property has one. That bites at RUNTIME on a real
        /// config, not at compile time: `use_patch_position_encoding` is absent from Mage-VL's
        /// own `config.json`, so the synthesized decoder rejected the model's own file.
        /// Every key that is optional in practice must be `decodeIfPresent`.
        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            func v<T: Decodable>(_ k: CodingKeys, _ d: T) throws -> T {
                try c.decodeIfPresent(T.self, forKey: k) ?? d
            }
            hiddenSize = try v(.hiddenSize, 1024)
            numHiddenLayers = try v(.numHiddenLayers, 24)
            numAttentionHeads = try v(.numAttentionHeads, 16)
            intermediateSize = try v(.intermediateSize, 4096)
            patchSize = try v(.patchSize, 16)
            numChannels = try v(.numChannels, 3)
            layerNormEps = try v(.layerNormEps, 1e-6)
            layerNormType = try v(.layerNormType, "layer_norm")
            ropeTheta = try v(.ropeTheta, 10000)
            spatialMergeSize = try v(.spatialMergeSize, 2)
            outHiddenSize = try v(.outHiddenSize, 2560)
            frameWindowsSize = try v(.frameWindowsSize, 4)
            useHead = try v(.useHead, false)
            maxPositionEmbeddings = try v(.maxPositionEmbeddings, 8192)
            usePatchPositionEncoding = try v(.usePatchPositionEncoding, false)
        }
    }

    /// Present when the checkpoint was quantized by `mlx_vlm.convert` (weights carry
    /// `.scales`/`.biases` siblings and are stored as packed uint32).
    public struct QuantizationSpec: Codable, Sendable {
        public var groupSize: Int
        public var bits: Int
        public var mode: String

        enum CodingKeys: String, CodingKey {
            case groupSize = "group_size"
            case bits
            case mode
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            groupSize = try c.decodeIfPresent(Int.self, forKey: .groupSize) ?? 64
            bits = try c.decodeIfPresent(Int.self, forKey: .bits) ?? 4
            mode = try c.decodeIfPresent(String.self, forKey: .mode) ?? "affine"
        }
    }

    public var quantization: QuantizationSpec?
    public var textConfig: TextConfiguration = .init()
    public var visionConfig: VisionConfiguration = .init()
    public var imageTokenId: Int = 151655
    public var videoTokenId: Int = 151656
    public var visionStartTokenId: Int = 151652
    public var visionEndTokenId: Int = 151653

    enum CodingKeys: String, CodingKey {
        case quantization
        case textConfig = "text_config"
        case visionConfig = "vision_config"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
        case visionStartTokenId = "vision_start_token_id"
        case visionEndTokenId = "vision_end_token_id"
    }

    public init() {}

    /// Same reason as `VisionConfiguration.init(from:)` — synthesized decoding would require
    /// every key, including ones Mage-VL's config.json omits.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        quantization = try c.decodeIfPresent(QuantizationSpec.self, forKey: .quantization)
        textConfig = try c.decodeIfPresent(TextConfiguration.self, forKey: .textConfig) ?? .init()
        visionConfig = try c.decodeIfPresent(VisionConfiguration.self, forKey: .visionConfig) ?? .init()
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 151655
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 151656
        visionStartTokenId = try c.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 151652
        visionEndTokenId = try c.decodeIfPresent(Int.self, forKey: .visionEndTokenId) ?? 151653
    }

    public static func load(from url: URL) throws -> MageVLConfig {
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(MageVLConfig.self, from: data)
    }
}
