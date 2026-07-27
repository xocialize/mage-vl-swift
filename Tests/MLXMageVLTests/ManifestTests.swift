import MLXToolKit
import XCTest

@testable import MLXMageVL

/// Offline manifest checks (no kernel runs — a green suite here does NOT mean the model works).
final class ManifestTests: XCTestCase {

    func testServesBothAnalysisSurfaces() {
        let caps = Set(MageVLPackage.manifest.surfaces.map(\.capability))
        XCTAssertEqual(caps, [.imageAnalysis, .videoAnalysis],
                       "one model, two surfaces, one package")
    }

    /// C7/C8: both layers are Apache-2.0, verified by raw-file fetch rather than a badge.
    func testLicenseIsPermissiveOnBothLayers() {
        let l = MageVLPackage.manifest.license
        XCTAssertEqual(l.weightLicense, .apache2)
        XCTAssertEqual(l.portCodeLicense, .apache2)
    }

    func testProvenancePointsAtUpstream() {
        XCTAssertEqual(MageVLPackage.manifest.provenance.sourceRepo, "microsoft/Mage-VL")
    }

    /// Adding a field to a shipped configuration must not break persisted registrations:
    /// a synthesized decoder would make every new key required.
    func testConfigurationDecodesFromAPreFieldPayload() throws {
        let json = Data("{}".utf8)
        let c = try JSONDecoder().decode(MageVLConfiguration.self, from: json)
        XCTAssertEqual(c.visualTokenBudget, 4096)
        XCTAssertEqual(c.frameCount, 16)
    }

    /// The default frame count is a MEMORY-ADMISSIBILITY decision, not a taste one, so it is
    /// pinned. Measured on a 960x540-class clip (~2040 patches/frame): 16 frames peaks at
    /// 23 GB, 32 frames at **52 GB** — inadmissible on most machines, and 4x the model's own
    /// trained 4096-token budget. Raising this without re-measuring is the regression.
    func testDefaultFrameCountStaysWithinMeasuredEnvelope() {
        let c = MageVLConfiguration()
        XCTAssertLessThanOrEqual(c.frameCount, 16, "raising this needs a fresh --mem-bench")
        // ~2040 patches/frame at 960x540, folded 2x2 -> tokens.
        let approxTokens = c.frameCount * 2040 / 4
        XCTAssertLessThanOrEqual(
            approxTokens, 3 * c.visualTokenBudget,
            "default sampling would exceed 3x the model's trained visual token budget")
    }
}
