// MAT gate — the package's WeightSourcing declarations (offline; nothing downloads).
//
// The engine executes materialisation (contract 1.24.0); the package only DECLARES what a fresh
// machine needs. Getting the declaration wrong fails at first run on someone else's machine,
// which is precisely why it is gated here rather than discovered there.

import Foundation
import MLXServeConformance
import MLXToolKit
import XCTest

@testable import MLXMageVL

final class MaterializationTests: XCTestCase {

    func testMATGate() {
        let report = MaterializationConformance.check(
            freshConfiguration: MageVLConfiguration())
        XCTAssertTrue(report.passed, report.summary)
    }

    /// With no store root and no explicit directory, everything is missing — the fresh-machine
    /// case the engine routes to `needsDownload`.
    func testEverythingMissingWithoutAStore() {
        let c = MageVLConfiguration()
        XCTAssertEqual(c.missingWeightSources(storeRoot: nil).count, c.weightSources.count)
    }

    /// The globs must EXCLUDE the DCVC CUDA runtime and the Tier-3 streaming gate — ~1.3 GB a
    /// first run would otherwise pull and never open.
    func testGlobsExcludeUnusedArtifacts() throws {
        let globs = try XCTUnwrap(MageVLConfiguration().weightSources.first?.matching)
        XCTAssertFalse(globs.contains { $0.contains("neural_codec") })
        XCTAssertFalse(globs.contains { $0.contains("streammind") })
        // …but must include what load() actually opens.
        for required in ["model-*.safetensors", "config.json", "tokenizer.json", "chat_template.jinja"] {
            XCTAssertTrue(globs.contains(required), "missing glob \(required)")
        }
    }
}
