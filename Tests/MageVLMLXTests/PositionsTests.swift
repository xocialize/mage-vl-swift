import MLX
import XCTest

@testable import MageVLMLX

/// Mirrors `mlx_vlm/tests/test_mage_vl_positions.py` so the two ports cannot drift.
///
/// In Swift this is the PRIMARY path, not a fallback: there is no Python processor here, so
/// every position fed to the 3D RoPE and the merger comes from `PatchPositions.forGrid`.
/// The expectations were validated against the real processor's output for `dog.jpg`
/// (a 1x128x64 grid, 8192 rows, matching row-for-row).
final class PositionsTests: XCTestCase {

    private func rows(_ grid: [(t: Int, h: Int, w: Int)], merge: Int = 2) -> [[Int32]] {
        let a = PatchPositions.forGrid(grid, spatialMergeSize: merge)
        let flat = a.asArray(Int32.self)
        return stride(from: 0, to: flat.count, by: 3).map { Array(flat[$0 ..< $0 + 3]) }
    }

    func testFirstBlockIs2x2RowMajor() {
        let r = rows([(t: 1, h: 4, w: 4)])
        XCTAssertEqual(Array(r.prefix(8)), [
            [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],   // block (0,0)
            [0, 0, 2], [0, 0, 3], [0, 1, 2], [0, 1, 3],   // block (0,1)
        ])
    }

    /// The merger folds each run of 4 into one token — they must share one 2x2 cell, or the
    /// fold silently mixes unrelated patches.
    func testEveryGroupOfFourSharesOneMergeCell() {
        let r = rows([(t: 1, h: 8, w: 6)])
        for g in stride(from: 0, to: r.count, by: 4) {
            let cells = Set((0 ..< 4).map { "\(r[g + $0][0]):\(r[g + $0][1] / 2):\(r[g + $0][2] / 2)" })
            XCTAssertEqual(cells.count, 1, "merge group at \(g) spans \(cells)")
        }
    }

    func testCoversGridExactlyOnce() {
        let grid = [(t: 2, h: 8, w: 6)]
        let r = rows(grid)
        XCTAssertEqual(r.count, 2 * 8 * 6)
        XCTAssertEqual(Set(r.map { "\($0)" }).count, r.count, "duplicate positions")
        XCTAssertEqual(PatchPositions.tokenCount(grid, spatialMergeSize: 2), 2 * 8 * 6 / 4)
    }

    /// All of frame 0 precedes frame 1 — the rope's t lane depends on this ordering.
    func testTemporalAxisIsOutermost() {
        let r = rows([(t: 3, h: 4, w: 4)])
        let perFrame = 4 * 4
        for f in 0 ..< 3 {
            for i in (f * perFrame) ..< ((f + 1) * perFrame) {
                XCTAssertEqual(r[i][0], Int32(f))
            }
        }
    }

    func testDogExampleShape() {
        let grid = [(t: 1, h: 128, w: 64)]
        let a = PatchPositions.forGrid(grid, spatialMergeSize: 2)
        XCTAssertEqual(a.shape, [8192, 3])
        XCTAssertEqual(PatchPositions.tokenCount(grid, spatialMergeSize: 2), 2048)
    }
}
