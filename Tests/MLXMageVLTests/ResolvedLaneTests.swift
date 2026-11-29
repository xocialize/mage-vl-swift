// The lane's own quant (AB-A-0219).
//
// `MageVLConfiguration` carries the package's `MageVLQuant`. Until it also adopted the engine's
// `QuantConfigured`, `ResolvedLane(manifest:configuration:)` found no quant and fell back to
// largest-that-fits, so an int8 lane was labelled `footprintQuant: bf16` (with the right bytes,
// which come from the `FootprintConfigured` hints). A host that reads the label — a plugin's lane
// name, a footprint row — saw bf16.
//
// Offline, declarations only: no MLX kernel runs and no weight is read.

import Foundation
import MLXServeCore
import MLXToolKit
import XCTest

@testable import MLXMageVL

final class ResolvedLaneTests: XCTestCase {

    private func lane(_ quant: MageVLQuant, budgetBytes: UInt64? = nil) -> ResolvedLane {
        ResolvedLane(manifest: MageVLPackage.manifest,
                     configuration: MageVLConfiguration(quant: quant),
                     budgetBytes: budgetBytes)
    }

    /// The ask: each lane reports its own quant, and the footprint row it resolved from is that
    /// quant's — not the largest declared one.
    func testEachLaneIsLabelledWithItsOwnQuant() {
        let int8 = lane(.int8)
        XCTAssertEqual(int8.quant, .int8)
        XCTAssertEqual(int8.footprintQuant, .int8, "the int8 lane used to say bf16 here")

        let bf16 = lane(.bf16)
        XCTAssertEqual(bf16.quant, .bf16)
        XCTAssertEqual(bf16.footprintQuant, .bf16)
    }

    /// The label no longer depends on the machine. Largest-that-fits picked a row from the
    /// budget, so the same int8 configuration read bf16 on a large Mac and int8 on a small one,
    /// and a bf16 configuration read int8 where bf16 did not fit.
    func testTheLabelDoesNotDependOnTheBudget() {
        for budget: UInt64? in [nil, 128_000_000_000, 8_000_000_000, 1_000_000_000] {
            XCTAssertEqual(lane(.int8, budgetBytes: budget).footprintQuant, .int8, "\(budget ?? 0)")
            XCTAssertEqual(lane(.bf16, budgetBytes: budget).footprintQuant, .bf16, "\(budget ?? 0)")
        }
    }

    /// No output change: the bytes admission charges are the hints', exactly as before the
    /// conformance, and both surfaces stay served on both quants.
    func testTheBytesAndSurfacesAreUnchanged() {
        for quant in MageVLQuant.allCases {
            let resolved = lane(quant)
            XCTAssertEqual(resolved.persistentBytes, MageVLFootprint.residentBytes(for: quant))
            XCTAssertEqual(resolved.persistentSource, .hint)
            XCTAssertEqual(resolved.peakTransientBytes, MageVLFootprint.activationBytesAtDefault)
            XCTAssertEqual(resolved.peakTransientSource, .hint)
            XCTAssertEqual(resolved.activationScaling,
                           MageVLFootprint.lane(tokens: MageVLFootprint.defaultTokens).scaling)
            XCTAssertEqual(Set(resolved.capabilities), [.imageAnalysis, .videoAnalysis])
        }
        // The figures the ask quotes for the int8 lane.
        XCTAssertEqual(lane(.int8).persistentBytes, 5_500_000_000)
        XCTAssertEqual(lane(.int8).peakTransientBytes, 6_500_000_000)
    }

    /// The engine finds the quant the way it looks for it: a dynamic cast to `QuantConfigured`.
    /// The package's own choice is `checkpoint`; the initializer label, the raw value a host
    /// names a lane by, and the persisted key keep their 0.4.x spelling.
    func testTheConformanceKeepsTheInitializerAndThePersistedKey() throws {
        let configuration = MageVLConfiguration(quant: .int8)
        XCTAssertEqual(configuration.checkpoint, MageVLQuant.int8)
        XCTAssertEqual(configuration.quant, Quant.int8)
        XCTAssertEqual(configuration.quant.rawValue, "int8")
        XCTAssertEqual((configuration as any PackageConfiguration as? QuantConfigured)?.quant, .int8)
        XCTAssertEqual((MageVLConfiguration() as any PackageConfiguration as? QuantConfigured)?.quant,
                       .bf16, "the default checkpoint is bf16")
        for quant in MageVLQuant.allCases {
            XCTAssertEqual(quant.engineQuant.rawValue, quant.rawValue)
            XCTAssertTrue(MageVLPackage.manifest.requirements.footprints
                .contains { $0.quant == quant.engineQuant }, "\(quant) has a footprint row")
        }

        let encoded = try JSONEncoder().encode(configuration)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        XCTAssertEqual(object["quant"] as? String, "int8")
        XCTAssertNil(object["checkpoint"])
        XCTAssertEqual(try JSONDecoder().decode(MageVLConfiguration.self, from: encoded).checkpoint, .int8)
        // A payload written by 0.4.x.
        let old = Data(#"{"quant":"int8","visualTokenBudget":4096,"frameCount":16}"#.utf8)
        XCTAssertEqual(try JSONDecoder().decode(MageVLConfiguration.self, from: old).checkpoint, .int8)
    }
}
