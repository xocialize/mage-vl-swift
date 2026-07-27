import Foundation
import MLX

/// Patch positions in the processor's 2x2 block order.
///
/// In Python this was a fallback — the Qwen2VL-style processor supplies `patch_positions`
/// directly. **In Swift it is the primary path**: there is no Python processor here, so we must
/// derive them. The ordering below is not an assumption: it was validated against what the real
/// processor emitted for `microsoft/Mage-VL`'s own `examples/dog.jpg` — a (1, 128, 64) grid,
/// 8192 positions, matching row-for-row exactly. Regression-tested in the Python port
/// (`test_mage_vl_positions.py`) and mirrored by `PositionsTests` here.
///
/// The ordering matters twice over: the merger folds each consecutive run of `merge^2` patches
/// into one token, so a run that straddles two 2x2 cells silently mixes unrelated patches; and
/// the 3D RoPE reads (t, h, w) per row, so a wrong walk mislabels every position. Both failures
/// are silent — plausible output, degraded quality.
public enum PatchPositions {

    /// Rows of [t, h, w] for the given grid, t-major then 2x2 blocks, row-major within a block.
    public static func forGrid(
        _ grid: [(t: Int, h: Int, w: Int)], spatialMergeSize merge: Int
    ) -> MLXArray {
        var rows: [Int32] = []
        var count = 0
        for (t, h, w) in grid {
            precondition(h % merge == 0 && w % merge == 0,
                         "grid \(h)x\(w) is not divisible by spatial_merge_size \(merge)")
            rows.reserveCapacity(rows.count + t * h * w * 3)
            for ti in 0 ..< t {
                for hb in 0 ..< (h / merge) {
                    for wb in 0 ..< (w / merge) {
                        for dh in 0 ..< merge {
                            for dw in 0 ..< merge {
                                rows.append(Int32(ti))
                                rows.append(Int32(hb * merge + dh))
                                rows.append(Int32(wb * merge + dw))
                                count += 1
                            }
                        }
                    }
                }
            }
        }
        return MLXArray(rows, [count, 3])
    }

    /// Number of LLM tokens a grid produces after the `merge^2` fold.
    public static func tokenCount(
        _ grid: [(t: Int, h: Int, w: Int)], spatialMergeSize merge: Int
    ) -> Int {
        grid.reduce(0) { $0 + ($1.t * $1.h * $1.w) / (merge * merge) }
    }
}
