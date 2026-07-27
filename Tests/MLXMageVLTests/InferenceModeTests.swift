// C14 / INF gate — the loaded graph must be in inference mode.
//
// Mage-VL has no BatchNorm, and `attention_dropout` is 0.0, so the posture is low-risk — but the
// gate is about the CHOKE POINT, not the current layer inventory. `MageVL.loadWeights(from:)` is
// the single place `train(false)` is called, and `MageVLMLX` is a public library product, so
// `MageVL(config)` + `loadWeights(...)` is a supported path that must not leave training mode on.
// Every fleet C14 finding traced back to fix-by-repetition across call sites.

import MLXServeConformance
import MLXServeConformanceNN
import XCTest

@testable import MLXMageVL

extension MageVLPackage: InferenceModeInspectable {
    public func inferenceModeFlags() -> [InferenceModeConformance.ModuleTrainingFlag] {
        InferenceModeConformance.flags(of: inferenceModeGraphs)
    }
}

final class InferenceModeTests: XCTestCase {

    /// INF-1: an UNLOADED package reports an empty graph and must FAIL — that is the gate proving
    /// it inspects something real rather than vacuously passing.
    func testINFFailsOnUnloadedPackage() async {
        let package = MageVLPackage(configuration: MageVLConfiguration())
        let report = await InferenceModeConformance.check(
            flags: package.inferenceModeFlags(), posture: .moduleGraph)
        XCTAssertFalse(report.passed, "an empty graph must not pass INF-1")
    }
}
