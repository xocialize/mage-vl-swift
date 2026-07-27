import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

/// Stock Qwen3-4B-Instruct-2507 decoder, translated here rather than reused.
///
/// The Python port did NOT need this: `mlx_vlm.models.qwen3.LanguageModel` already accepts
/// `inputs_embeds`, so `language.py` there is a one-line re-export. Swift has no equivalent —
/// verified against mlx-swift-lm 3.31.x rather than assumed:
///
///   * `MLXLLM.Qwen3Attention` / `Qwen3MLP` / `Qwen3TransformerBlock` are all **internal**, so a
///     stack cannot be composed from them.
///   * `Qwen3ModelInner` is public but its `layers` are **fileprivate** and its
///     `callAsFunction(_:cache:)` calls `embedTokens(inputs)` itself — there is no seam to inject
///     embeddings through.
///   * `MLXVLM.Qwen3VL`'s language half does take `inputEmbeddings:`, but it is mRoPE-based;
///     Mage-VL uses flat 1-D positions and reserves 3D mRoPE as future work.
///
/// Rope is plain 1-D advanced by the cache offset — matching Mage-VL's `rope_type: "default"`
/// and `modeling_mage_vl.py:1269` ("Use simple 1D position_ids").
public final class Qwen3Attention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let rope: RoPE

    public init(_ c: MageVLConfig.TextConfiguration) {
        heads = c.numAttentionHeads
        kvHeads = c.numKeyValueHeads
        headDim = c.headDim
        scale = pow(Float(headDim), -0.5)

        _qProj.wrappedValue = Linear(c.hiddenSize, heads * headDim, bias: false)
        _kProj.wrappedValue = Linear(c.hiddenSize, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(c.hiddenSize, kvHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * headDim, c.hiddenSize, bias: false)
        // Qwen3 normalises per-head q and k before rope.
        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: c.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: c.rmsNormEps)
        rope = RoPE(dimensions: headDim, traditional: false, base: c.ropeTheta)
        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let B = x.dim(0), L = x.dim(1)

        var q = qProj(x).reshaped(B, L, heads, headDim).transposed(0, 2, 1, 3)
        var k = kProj(x).reshaped(B, L, kvHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(B, L, kvHeads, headDim).transposed(0, 2, 1, 3)

        q = qNorm(q)
        k = kNorm(k)

        let offset = cache?.offset ?? 0
        q = rope(q, offset: offset)
        k = rope(k, offset: offset)

        var keys = k, values = v
        if let cache {
            (keys, values) = cache.update(keys: k, values: v)
        }

        let out = MLXFast.scaledDotProductAttention(
            queries: q, keys: keys, values: values, scale: scale, mask: mask
        )
        return oProj(out.transposed(0, 2, 1, 3).reshaped(B, L, heads * headDim))
    }
}

public final class Qwen3MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    public init(_ c: MageVLConfig.TextConfiguration) {
        _gate.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _up.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _down.wrappedValue = Linear(c.intermediateSize, c.hiddenSize, bias: false)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray { down(silu(gate(x)) * up(x)) }
}

public final class Qwen3Block: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen3Attention
    @ModuleInfo(key: "mlp") var mlp: Qwen3MLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    public init(_ c: MageVLConfig.TextConfiguration) {
        _selfAttn.wrappedValue = Qwen3Attention(c)
        _mlp.wrappedValue = Qwen3MLP(c)
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        var h = x + selfAttn(inputLayerNorm(x), mask: mask, cache: cache)
        h = h + mlp(postAttentionLayerNorm(h))
        return h
    }
}

/// The decoder stack. Takes EMBEDDINGS, which is the whole reason it exists.
public final class Qwen3Decoder: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") public var layers: [Qwen3Block]
    @ModuleInfo(key: "norm") public var norm: RMSNorm

    public init(_ c: MageVLConfig.TextConfiguration) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: c.vocabSize, dimensions: c.hiddenSize)
        _layers.wrappedValue = (0 ..< c.numHiddenLayers).map { _ in Qwen3Block(c) }
        _norm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        super.init()
    }

    public func callAsFunction(
        inputEmbeddings: MLXArray, cache: [KVCache]? = nil
    ) -> MLXArray {
        var h = inputEmbeddings
        // Single-cache overload: the [KVCache]? form is deprecated and the MLXArray? form is
        // @_disfavoredOverload, so naming the cache element explicitly is what keeps this on
        // the supported path.
        let mask = createAttentionMask(h: h, cache: cache?.first)
        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache?[i])
        }
        return norm(h)
    }
}
