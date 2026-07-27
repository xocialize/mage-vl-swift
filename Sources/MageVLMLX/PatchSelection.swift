import Foundation
import MLX

/// Codec-aligned sparsity: keep the visually important patches, drop the rest.
///
/// This is Mage-VL's actual thesis — spend visual tokens where a codec spends bits — and the
/// encoder is built for it: it consumes a variable-length token sequence with explicit
/// `patch_positions`, so dropping patches is a *preprocessing* decision, not a model change.
///
/// ## Selection must happen at 2x2 BLOCK granularity, never per patch
///
/// The merger folds each consecutive run of `merge²` patches into one token
/// (`reshaped([-1, contextDim * merge²])`). Dropping individual patches would break that
/// grouping: the reshape would still succeed on any multiple of 4, silently folding patches from
/// *different* spatial cells into one token. Shapes stay valid, output degrades quietly.
///
/// This is why the reference scores `patch_scores -> block_scores` before selecting
/// (`codec_patch_gop/scoring.py: patch_scores_to_block_scores`). Selecting whole blocks keeps
/// every fold spatially coherent by construction.
public enum PatchSelection {

    /// Keep every patch of the anchor frame plus the top-scoring blocks elsewhere, inside
    /// `tokenBudget` merged tokens.
    ///
    /// Mirrors the Mage-ViT card: "keeps every anchor (I-frame) patch plus the top-k
    /// motion-salient predicted (P-frame) patches". With uniform sampling there is no true
    /// I-frame, so frame 0 is the anchor.
    ///
    /// - Parameter blockScores: one score per 2x2 block, in the same block order the processor
    ///   emits (t-major, then block-row, then block-column).
    /// - Returns: kept PATCH indices, ascending, always a multiple of `merge²`.
    public static func keep(
        blockScores: [Float],
        grid: (t: Int, h: Int, w: Int),
        spatialMergeSize merge: Int,
        tokenBudget: Int,
        anchorFrames: Int = 1
    ) -> [Int] {
        let blocksPerFrame = (grid.h / merge) * (grid.w / merge)
        let per = merge * merge
        precondition(blockScores.count == blocksPerFrame * grid.t,
                     "expected \(blocksPerFrame * grid.t) block scores, got \(blockScores.count)")

        let anchorCount = min(anchorFrames, grid.t) * blocksPerFrame
        var kept = Set(0 ..< anchorCount)

        // Remaining budget goes to the highest-scoring non-anchor blocks.
        let remaining = max(0, tokenBudget - kept.count)
        if remaining > 0 && anchorCount < blockScores.count {
            let candidates = (anchorCount ..< blockScores.count)
                .sorted { blockScores[$0] > blockScores[$1] }
                .prefix(remaining)
            kept.formUnion(candidates)
        }

        // Expand blocks to their constituent patches, ascending.
        var patches: [Int] = []
        patches.reserveCapacity(kept.count * per)
        for block in kept.sorted() {
            for k in 0 ..< per { patches.append(block * per + k) }
        }
        return patches
    }

    /// Gather the kept patches and their positions.
    ///
    /// Positions come along unchanged — that is the whole reason this works. The 3D RoPE reads
    /// each patch's true (t, h, w), so a sparse sequence still carries correct spatio-temporal
    /// structure. Re-indexing positions to be dense would destroy exactly that.
    public static func apply(
        pixelValues: MLXArray,
        positions: MLXArray,
        keeping patches: [Int]
    ) -> (pixelValues: MLXArray, positions: MLXArray) {
        let idx = MLXArray(patches.map { Int32($0) }, [patches.count])
        return (pixelValues[idx], positions[idx])
    }

    /// Per-block importance from a per-pixel magnitude map (flow, residual, or a fused score).
    ///
    /// Mirrors the reference chain — percentile-normalise, sum into `patch` cells, then sum 2x2
    /// into blocks — so a Swift-side score is comparable with what `scoring.py` produces.
    public static func blockScores(
        magnitude: [Float],
        mapHeight: Int,
        mapWidth: Int,
        grid: (t: Int, h: Int, w: Int),
        spatialMergeSize merge: Int,
        percentile: Float = 95
    ) -> [Float] {
        let blocksH = grid.h / merge, blocksW = grid.w / merge
        var out = [Float](repeating: 0, count: grid.t * blocksH * blocksW)

        // Percentile normalisation, matching `mv_res_score_map`'s clip(x / pct, 0, 1).
        var sorted = magnitude.filter { $0.isFinite }
        sorted.sort()
        let pIndex = min(sorted.count - 1, max(0, Int(Float(sorted.count - 1) * percentile / 100)))
        let scale = max(sorted.isEmpty ? 1 : sorted[pIndex], 1e-6)

        let perFrame = mapHeight * mapWidth
        for t in 0 ..< grid.t {
            for by in 0 ..< blocksH {
                for bx in 0 ..< blocksW {
                    // The block covers merge*patch pixels per side in grid space; sample the
                    // magnitude map proportionally (it may be at a reduced resolution).
                    let y0 = by * mapHeight / blocksH, y1 = max(y0 + 1, (by + 1) * mapHeight / blocksH)
                    let x0 = bx * mapWidth / blocksW, x1 = max(x0 + 1, (bx + 1) * mapWidth / blocksW)
                    var sum: Float = 0
                    for y in y0 ..< y1 {
                        for x in x0 ..< x1 {
                            let i = t * perFrame + y * mapWidth + x
                            if i < magnitude.count { sum += min(magnitude[i] / scale, 1) }
                        }
                    }
                    out[t * blocksH * blocksW + by * blocksW + bx] = sum
                }
            }
        }
        return out
    }
}
