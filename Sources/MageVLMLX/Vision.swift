import Foundation
import MLX
import MLXFast
import MLXNN

/// Mage-ViT — the codec-native visual encoder.
///
/// Isomorphic to `mlx_vlm/models/mage_vl/vision.py`, which is itself isomorphic to the hub's
/// `modeling_mage_vl.py`. Diff the three and you should see only language/op substitutions.
///
/// THREE UPSTREAM BEHAVIOURS ARE REPRODUCED DELIBERATELY. Each looks like a bug; each is baked
/// into the trained weights, and all three are confirmed correct by the Python port's parity
/// (rel ≤ 4e-5, cosine 1.0, across four grids including t = 0–63). Do not "fix" them:
///
///  1. `rotateHalf` is INTERLEAVED — (x1,x2,x3,x4) → (-x2,x1,-x4,x3) — not the usual split-half.
///     Upstream's own docstring says "to match Source model's implementation."
///  2. The rope table is `concat([freqs, freqs])`, so under an interleaved rotation the cos/sin
///     at lanes 2i and 2i+1 come from DIFFERENT frequencies. Textbook RoPE pairs equal ones.
///  3. The tap is the LAST hidden state despite upstream's comment saying "second-to-last" —
///     the code reads `hidden_states[-1]`. Follow the code. An off-by-one on exactly this tap
///     is what broke the Anima port.

/// Interleaved rotation: (x1, x2, x3, x4) -> (-x2, x1, -x4, x3).
@inlinable
public func rotateHalfInterleaved(_ x: MLXArray) -> MLXArray {
    let shape = x.shape
    let pairs = x.reshaped(Array(shape.dropLast()) + [shape[shape.count - 1] / 2, 2])
    let even = pairs[.ellipsis, 0]
    let odd = pairs[.ellipsis, 1]
    return stacked([-odd, even], axis: -1).reshaped(shape)
}

/// q, k: (B, H, L, D) · freqs: (B, L, D). Computed in fp32 like upstream.
@inlinable
public func applyRotaryPosEmb(
    _ q: MLXArray, _ k: MLXArray, freqs: MLXArray
) -> (MLXArray, MLXArray) {
    let origDType = q.dtype
    let qf = q.asType(.float32)
    let kf = k.asType(.float32)
    let cosF = expandedDimensions(cos(freqs), axis: 1).asType(.float32)
    let sinF = expandedDimensions(sin(freqs), axis: 1).asType(.float32)
    let qe = (qf * cosF) + (rotateHalfInterleaved(qf) * sinF)
    let ke = (kf * cosF) + (rotateHalfInterleaved(kf) * sinF)
    return (qe.asType(origDType), ke.asType(origDType))
}

/// 3D (T,H,W) rotary frequency constructor with a 4:6:6 split of headDim/2.
///
/// Deliberately NOT a `Module`, and the frequency tables are held as plain `[Float]`.
/// Upstream registers them as **non-persistent buffers** — they are derived from config, never
/// stored in the checkpoint. An `MLXArray` stored property on a `Module` is reflected as a
/// PARAMETER, so `update(parameters:verify: [.all])` would demand `invFreqT/H/W` from the
/// weights and fail the load. Holding them as Swift arrays and lifting to `MLXArray` per call
/// keeps them out of the parameter tree; the tables are 8/12/12 floats, so the cost is nil.
public struct VisionRotaryEmbedding: Sendable {
    public let headDim: Int
    public let half: Int
    let tSize: Int
    let hSize: Int
    let wSize: Int
    let invFreqT: [Float]
    let invFreqH: [Float]
    let invFreqW: [Float]

    public init(_ config: MageVLConfig.VisionConfiguration) {
        let hd = config.hiddenSize / config.numAttentionHeads
        precondition(hd % 16 == 0, "head_dim must be divisible by 16")
        let hf = hd / 2
        precondition(hf % 16 == 0, "head_dim/2 must be divisible by 16 to split 4:6:6")
        headDim = hd
        half = hf
        let unit = hf / 16
        tSize = 4 * unit
        hSize = 6 * unit
        wSize = 6 * unit

        let base = Double(config.ropeTheta)
        // NOTE the exponent: arange(size)/size, NOT the conventional arange(0, d, 2)/d.
        func inv(_ n: Int) -> [Float] {
            (0 ..< n).map { Float(1.0 / pow(base, Double($0) / Double(n))) }
        }
        invFreqT = inv(tSize)
        invFreqH = inv(hSize)
        invFreqW = inv(wSize)
    }

    /// patchPositions: (L, 3) of [t, h, w] -> freqs (L, half).
    public func callAsFunction(_ patchPositions: MLXArray) -> MLXArray {
        let t = patchPositions[0..., 0].asType(.float32)
        let h = patchPositions[0..., 1].asType(.float32)
        let w = patchPositions[0..., 2].asType(.float32)
        let ft = outer(t, MLXArray(invFreqT))
        let fh = outer(h, MLXArray(invFreqH))
        let fw = outer(w, MLXArray(invFreqW))
        return concatenated([ft, fh, fw], axis: -1)
    }
}

/// Patch embedding over patches already in 2x2 block order.
public final class MageVLVisionEmbeddings: Module {
    @ModuleInfo(key: "patch_embedding") public var patchEmbedding: Conv2d
    let embedDim: Int
    let patchSize: Int
    let inChannels: Int

    public init(_ config: MageVLConfig.VisionConfiguration) {
        embedDim = config.hiddenSize
        patchSize = config.patchSize
        inChannels = config.numChannels
        _patchEmbedding.wrappedValue = Conv2d(
            inputChannels: config.numChannels,
            outputChannels: config.hiddenSize,
            kernelSize: IntOrPair(config.patchSize),
            stride: IntOrPair(config.patchSize),
            bias: false
        )
        super.init()
    }

    public func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        // Upstream views as (N, C, P, P); MLX convolutions are NHWC, so land in (N, P, P, C).
        let x = hiddenStates
            .reshaped([-1, inChannels, patchSize, patchSize])
            .transposed(0, 2, 3, 1)
        return patchEmbedding(x).reshaped([-1, embedDim])
    }
}

/// Merge spatialMergeSize^2 patches into one and project to the LLM width.
public final class MageVLVisionPatchMerger: Module {
    @ModuleInfo(key: "ln_q") public var lnQ: LayerNorm
    // Upstream is an nn.Sequential, so the weight keys are mlp.0 and mlp.2 (index 1 is GELU).
    @ModuleInfo(key: "mlp") public var mlp: [Module]
    let hiddenSize: Int

    public init(dim: Int, contextDim: Int, spatialMergeSize: Int, layerNormEps: Float) {
        hiddenSize = contextDim * spatialMergeSize * spatialMergeSize
        _lnQ.wrappedValue = LayerNorm(dimensions: contextDim, eps: layerNormEps)
        _mlp.wrappedValue = [
            Linear(hiddenSize, hiddenSize),
            GELU(),
            Linear(hiddenSize, dim),
        ]
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = lnQ(x).reshaped([-1, hiddenSize])
        for layer in mlp {
            if let l = layer as? Linear { h = l(h) } else if let g = layer as? GELU { h = g(h) }
        }
        return h
    }
}

public final class MageVLVisionAttention: Module {
    @ModuleInfo(key: "qkv") public var qkv: Linear
    @ModuleInfo(key: "proj") public var proj: Linear
    let numHeads: Int
    let headDim: Int
    let embedDim: Int
    let scale: Float

    public init(_ config: MageVLConfig.VisionConfiguration) {
        embedDim = config.hiddenSize
        numHeads = config.numAttentionHeads
        headDim = config.hiddenSize / config.numAttentionHeads
        scale = pow(Float(headDim), -0.5)
        _qkv.wrappedValue = Linear(embedDim, embedDim * 3)
        _proj.wrappedValue = Linear(embedDim, embedDim)
        super.init()
    }

    public func callAsFunction(
        _ hiddenStates: MLXArray, mask: MLXArray?, rotaryPosEmb: MLXArray?
    ) -> MLXArray {
        let B = hiddenStates.dim(0), L = hiddenStates.dim(1)
        // (B, L, 3*H*D) -> (B, L, 3, H, D) -> (3, B, H, L, D). The QKV split is CONTIGUOUS per
        // projection, not head-interleaved — keep this exact order.
        let packed = qkv(hiddenStates)
            .reshaped([B, L, 3, numHeads, headDim])
            .transposed(2, 0, 3, 1, 4)
        var q = packed[0], k = packed[1]
        let v = packed[2]

        if let freqs = rotaryPosEmb {
            (q, k) = applyRotaryPosEmb(q, k, freqs: freqs)
        }

        let out = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: mask
        )
        return proj(out.transposed(0, 2, 1, 3).reshaped([B, L, embedDim]))
    }
}

public final class SiglipMLP: Module {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear
    // hidden_act is "gelu": the EXACT erf gelu, not the tanh approximation.
    let act = GELU()

    public init(_ config: MageVLConfig.VisionConfiguration) {
        _fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize)
        _fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(act(fc1(x))) }
}

public final class MageVLVisionEncoderLayer: Module {
    @ModuleInfo(key: "self_attn") public var selfAttn: MageVLVisionAttention
    @ModuleInfo(key: "layer_norm1") public var layerNorm1: LayerNorm
    @ModuleInfo(key: "mlp") public var mlp: SiglipMLP
    @ModuleInfo(key: "layer_norm2") public var layerNorm2: LayerNorm

    public init(_ config: MageVLConfig.VisionConfiguration) {
        _selfAttn.wrappedValue = MageVLVisionAttention(config)
        _layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        _mlp.wrappedValue = SiglipMLP(config)
        _layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        super.init()
    }

    public func callAsFunction(
        _ hiddenStates: MLXArray, mask: MLXArray?, rotaryPosEmb: MLXArray?
    ) -> MLXArray {
        var h = hiddenStates + selfAttn(layerNorm1(hiddenStates), mask: mask, rotaryPosEmb: rotaryPosEmb)
        h = h + mlp(layerNorm2(h))
        return h
    }
}

public final class MageVLVisionEncoder: Module {
    @ModuleInfo(key: "layers") public var layers: [MageVLVisionEncoderLayer]

    public init(_ config: MageVLConfig.VisionConfiguration) {
        _layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in
            MageVLVisionEncoderLayer(config)
        }
        super.init()
    }

    public func callAsFunction(
        _ hiddenStates: MLXArray, mask: MLXArray?, rotaryPosEmb: MLXArray?
    ) -> MLXArray {
        var h = hiddenStates
        for layer in layers {
            h = layer(h, mask: mask, rotaryPosEmb: rotaryPosEmb)
        }
        return h
    }
}

/// Cumulative window boundaries; windows split a sample's frames into `fixedT` chunks.
public func buildCuSeqlens(grid: [(t: Int, h: Int, w: Int)], totalPatches: Int, fixedT: Int) -> [Int] {
    guard !grid.isEmpty else { return [0, totalPatches] }
    var cu = [0]
    var current = 0
    for (t, h, w) in grid {
        if fixedT > 0 && t > fixedT {
            for _ in 0 ..< (t / fixedT) {
                current += fixedT * h * w
                cu.append(current)
            }
            if t % fixedT != 0 {
                current += (t % fixedT) * h * w
                cu.append(current)
            }
        } else {
            current += t * h * w
            cu.append(current)
        }
    }
    return cu
}

public final class MageViT: Module {
    @ModuleInfo(key: "embeddings") public var embeddings: MageVLVisionEmbeddings
    @ModuleInfo(key: "layernorm_pre") public var layernormPre: LayerNorm
    @ModuleInfo(key: "encoder") public var encoder: MageVLVisionEncoder
    @ModuleInfo(key: "merger") public var merger: MageVLVisionPatchMerger

    public let videoRope: VisionRotaryEmbedding
    let config: MageVLConfig.VisionConfiguration

    public init(_ config: MageVLConfig.VisionConfiguration) {
        self.config = config
        _embeddings.wrappedValue = MageVLVisionEmbeddings(config)
        _layernormPre.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        _encoder.wrappedValue = MageVLVisionEncoder(config)
        _merger.wrappedValue = MageVLVisionPatchMerger(
            dim: config.outHiddenSize,
            contextDim: config.hiddenSize,
            spatialMergeSize: config.spatialMergeSize,
            layerNormEps: config.layerNormEps
        )
        videoRope = VisionRotaryEmbedding(config)
        super.init()
    }

    /// Additive mask confining attention to each temporal window; nil when there is one window.
    ///
    /// Window membership is derived from **each patch's own `t`**, not from the grid's `t·h·w`.
    /// That distinction only shows up once selection makes the sequence sparse: a grid-derived
    /// `cu_seqlens` describes the DENSE layout, so with 4096 kept patches out of 16128 it builds
    /// a 16128-wide mask against a 4096-long sequence. MLX catches that as a broadcast failure —
    /// but a subset that happened to be the right length would have silently mis-grouped
    /// attention instead. Deriving from positions is correct for dense and sparse alike, and
    /// reproduces the same windows in the dense case.
    func windowMask(patchPositions: MLXArray, dtype: DType) -> MLXArray? {
        let window = max(1, config.frameWindowsSize)
        let ts = patchPositions[0..., 0].asArray(Int32.self)
        let ids = ts.map { Int32(Int($0) / window) }
        guard let lo = ids.min(), let hi = ids.max(), lo != hi else { return nil }
        let total = ids.count
        let idArr = MLXArray(ids, [total])
        let same = expandedDimensions(idArr, axis: 1) .== expandedDimensions(idArr, axis: 0)
        let m = MLX.where(same, MLXArray(Float(0)), MLXArray(-Float.infinity)).asType(dtype)
        return expandedDimensions(expandedDimensions(m, axis: 0), axis: 0)
    }

    public func callAsFunction(
        pixelValues: MLXArray,
        patchPositions: MLXArray,
        grid: [(t: Int, h: Int, w: Int)]
    ) -> MLXArray {
        var h = embeddings(pixelValues)
        if h.ndim == 2 { h = expandedDimensions(h, axis: 0) }
        let totalPatches = h.dim(1)

        var freqs = videoRope(patchPositions)
        // Quirk 2: plain concat, NOT repeat_interleave.
        freqs = concatenated([freqs, freqs], axis: -1)
        if freqs.ndim == 2 { freqs = expandedDimensions(freqs, axis: 0) }

        h = layernormPre(h)

        precondition(patchPositions.dim(0) == totalPatches,
                     "positions (\(patchPositions.dim(0))) must match patches (\(totalPatches)) — "
                     + "after selection, pass the SELECTED positions, not the grid's")
        let mask = windowMask(patchPositions: patchPositions, dtype: h.dtype)

        // Quirk 3: the final layer output is the tap.
        let sequenceOutput = encoder(h, mask: mask, rotaryPosEmb: freqs)
        return merger(sequenceOutput)
    }
}
