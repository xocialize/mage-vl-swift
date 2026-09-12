// FIT gate — activation as a FUNCTION of `visualTokenBudget` (contract 1.41.0, AB-A-0073).
//
// Offline, declarations only, plus a REAL `MLXServeEngine` for the refusal: the point of the
// declaration is that a configuration registered above the measured 8192 ceiling has every run
// refused BEFORE load, and only the engine can show that. No MLX kernel runs; no weight is read.

import Foundation
import MLXServeConformance
import MLXServeCore
import MLXToolKit
import XCTest

@testable import MLXMageVL

final class FootprintTests: XCTestCase {

    private let imageRequest = ImageAnalysisRequest(
        image: Image(format: .png, data: Data()), prompt: "describe")
    private let videoRequest = VideoAnalysisRequest(
        video: Video(format: .mp4, data: Data()), prompt: "describe")

    private func check(_ report: FootprintConformance.Report, _ prefix: String) -> Bool? {
        report.checks.first { $0.name.hasPrefix(prefix) }?.passed
    }

    // MARK: The FIT gate

    /// The gate the ask names: quant-keyed pairs (FIT-1/2 per quant), the resolved lane pair for
    /// the shipped default, and FIT-3 (the configuration can actually be enforced).
    func testFITGateOnTheShippedDefault() {
        let report = FootprintConformance.check(
            manifest: MageVLPackage.manifest, configuration: MageVLConfiguration())
        XCTAssertTrue(report.passed, report.summary)
        for quant in ["bf16", "int8"] {
            XCTAssertEqual(check(report, "FIT-1 well-formed (\(quant))"), true, report.summary)
            XCTAssertEqual(check(report, "FIT-2 coherent (\(quant))"), true, report.summary)
        }
        XCTAssertEqual(check(report, "FIT-2 coherent (lane"), true, report.summary)
        XCTAssertEqual(check(report, "FIT-3"), true, report.summary)
        XCTAssertNil(check(report, "FIT-0"), "a scalar-only pass would be the false green")
    }

    /// The lane derives its pair from the budget, so coherence has to hold for EVERY budget a
    /// caller can set — below the image cap, at the default, between the chords, at the ceiling,
    /// and beyond it — on both quants.
    func testFITGateHoldsAcrossBudgetsAndQuants() {
        for quant in MageVLQuant.allCases {
            for budget in [512, 2048, 3906, 4096, 4097, 6144, 8192, 12288, 16384] {
                let report = FootprintConformance.check(
                    manifest: MageVLPackage.manifest,
                    configuration: MageVLConfiguration(quant: quant, visualTokenBudget: budget))
                XCTAssertTrue(report.passed, "\(quant) @ \(budget):\n\(report.summary)")
            }
        }
    }

    // MARK: The quant-keyed declaration

    /// Both quants declare the same chord — activations do not quantize — from (0, 0) through the
    /// measured ceiling point, with the scalar AT the ceiling (FIT-2's requirement).
    func testQuantKeyedDeclarationIsTheChordThroughTheMeasuredCeiling() throws {
        let footprints = MageVLPackage.manifest.requirements.footprints
        XCTAssertEqual(footprints.count, 2)
        for footprint in footprints {
            let scaling = try XCTUnwrap(footprint.activationScaling, "\(footprint.quant)")
            XCTAssertEqual(scaling.axis, .visualTokens)
            XCTAssertEqual(scaling.baseBytes, 0)
            XCTAssertEqual(scaling.measuredCeiling, 8192)
            XCTAssertEqual(scaling.bytesAtCeiling, MageVLFootprint.activationBytesAtCeiling)
            XCTAssertEqual(footprint.peakActivationBytes, scaling.bytesAtCeiling,
                           "the quant-keyed scalar is the model at the ceiling, not the default lane")
            XCTAssertTrue(scaling.isCovered(by: footprint.peakActivationBytes))
            // The declaration cannot drift below what was MEASURED (2026-09-12, phys_footprint
            // bytes, one process per number): the ceiling point on both quants, and rule 1 on
            // every measured point below it.
            XCTAssertGreaterThanOrEqual(scaling.bytesAtCeiling, 15_237_497_360)   // int8 @ 8192
            XCTAssertGreaterThanOrEqual(scaling.bytesAtCeiling, 15_208_349_960)   // bf16 @ 8192
            XCTAssertGreaterThanOrEqual(scaling.projectedBytes(at: 4032), 6_216_237_776)  // int8
            XCTAssertGreaterThanOrEqual(scaling.projectedBytes(at: 3871), 4_243_538_256)  // image cap
            XCTAssertGreaterThanOrEqual(scaling.projectedBytes(at: 2048), 3_221_225_472)  // 3.00 GiB
        }
        XCTAssertEqual(footprints[0].activationScaling, footprints[1].activationScaling)
    }

    // MARK: The lane pair, derived from the budget

    /// The arithmetic at the two measured points. 4096 keeps exactly the reserve it has always
    /// declared; 8192 reserves the model at the ceiling. Both pairs are coherent on their own.
    func testLaneHintArithmeticAtTheDefaultAndAtTheCeiling() throws {
        let shipped = MageVLConfiguration()
        XCTAssertEqual(shipped.visualTokenBudget, 4096)
        XCTAssertEqual(shipped.declaredVisualTokens, 4096, "the default is above the image cap")
        XCTAssertEqual(shipped.peakActivationBytesHint, 6_500_000_000)
        let defaultLane = try XCTUnwrap(shipped.activationScalingHint)
        XCTAssertEqual(defaultLane.axis, .visualTokens)
        XCTAssertEqual(defaultLane.measuredCeiling, 4096)
        XCTAssertEqual(defaultLane.bytesPerUnit, 6.5e9 / 4096)
        XCTAssertEqual(defaultLane.bytesAtCeiling, 6_500_000_000)

        let ceiling = MageVLConfiguration(visualTokenBudget: 8192)
        XCTAssertEqual(ceiling.peakActivationBytesHint, MageVLFootprint.activationBytesAtCeiling)
        let ceilingLane = try XCTUnwrap(ceiling.activationScalingHint)
        XCTAssertEqual(ceilingLane, MageVLFootprint.measuredChord,
                       "at the ceiling the lane IS the quant-keyed chord")
        XCTAssertEqual(ceilingLane.projectedBytes(at: 4096),
                       MageVLFootprint.activationBytesAtCeiling / 2,
                       "the measured chord at the default is the 1.5 GB the default lane avoids")
    }

    /// Between, below and beyond the measured points.
    func testLaneHintFollowsTheBudgetEverywhereElse() throws {
        // Between the chords: the steeper measured chord, ceiling = the budget itself.
        let between = MageVLConfiguration(visualTokenBudget: 6144)
        XCTAssertEqual(between.activationScalingHint?.measuredCeiling, 6144)
        XCTAssertEqual(between.activationScalingHint?.bytesPerUnit,
                       MageVLFootprint.measuredChord.bytesPerUnit)
        XCTAssertEqual(between.peakActivationBytesHint,
                       MageVLFootprint.measuredChord.projectedBytes(at: 6144))

        // Below the image cap the budget stops being the binding workload: an image request
        // still spends up to `maxPixels / (patch·merge)²` tokens, so the lane covers the cap.
        XCTAssertEqual(MageVLFootprint.imageTokenCap, 3906, "4,000,000 px / 32² px per token")
        let small = MageVLConfiguration(visualTokenBudget: 1024)
        XCTAssertEqual(small.declaredVisualTokens, 3906)
        XCTAssertEqual(small.activationScalingHint?.measuredCeiling, 3906)
        XCTAssertEqual(small.peakActivationBytesHint,
                       MageVLFootprint.defaultChord.projectedBytes(at: 3906))
        XCTAssertLessThan(try XCTUnwrap(small.peakActivationBytesHint), 6_500_000_000)
        // …and that reserve covers a max-size image, measured 2026-09-12 at 3,871 tokens.
        XCTAssertGreaterThanOrEqual(try XCTUnwrap(small.peakActivationBytesHint), 4_243_538_256)

        // Beyond the ceiling: the ceiling stays where it was measured and the reserve is the
        // largest measured figure — not an extrapolation — because nothing will run.
        let beyond = MageVLConfiguration(visualTokenBudget: 16384)
        XCTAssertEqual(beyond.activationScalingHint?.measuredCeiling, 8192)
        XCTAssertEqual(beyond.peakActivationBytesHint, MageVLFootprint.activationBytesAtCeiling)
        XCTAssertEqual(beyond.workloadUnits(for: imageRequest), 16384)
    }

    /// The lane's resident hint is the CONFIGURED quant's floor. Without it the governor's
    /// largest-that-fits fallback charges an int8 registration bf16's floor wherever bf16 fits.
    func testResidentHintFollowsTheConfiguredQuant() {
        XCTAssertEqual(MageVLConfiguration(quant: .bf16).residentBytesHint, 9_700_000_000)
        XCTAssertEqual(MageVLConfiguration(quant: .int8).residentBytesHint, 5_500_000_000)
        // Above the measured post-load floors (2026-09-12, largest of three reads each).
        XCTAssertGreaterThan(MageVLFootprint.residentBytes(for: .bf16), 9_506_561_416)
        XCTAssertGreaterThan(MageVLFootprint.residentBytes(for: .int8), 5_372_416_488)
        for footprint in MageVLPackage.manifest.requirements.footprints {
            let quant: MageVLQuant = footprint.quant == .bf16 ? .bf16 : .int8
            XCTAssertEqual(MageVLConfiguration(quant: quant).residentBytesHint,
                           footprint.residentBytes, "hint and manifest must agree")
        }
    }

    /// The budget is the workload for every request on both surfaces — never `nil`.
    func testWorkloadIsTheBudgetForEveryRequest() {
        let shipped = MageVLConfiguration()
        XCTAssertEqual(shipped.workloadUnits(for: imageRequest), 4096)
        XCTAssertEqual(shipped.workloadUnits(for: videoRequest), 4096)
        let raised = MageVLConfiguration(visualTokenBudget: 8192)
        XCTAssertEqual(raised.workloadUnits(for: imageRequest), 8192)
        XCTAssertEqual(raised.workloadUnits(for: videoRequest), 8192)
    }

    // MARK: Through a real engine

    /// The hazard this closes: a configuration registered ABOVE the measured ceiling. Every run
    /// on both surfaces is refused before admission — nothing becomes resident, no weight is
    /// touched — with the axis, the requested budget and the ceiling in the error.
    func testEngineRefusesABudgetBeyondTheMeasuredCeilingBeforeLoad() async throws {
        let engine = MLXServeEngine()
        let id = try await engine.register(
            MageVLPackage.registration,
            configuration: MageVLConfiguration(quant: .int8, visualTokenBudget: 16384))

        let requests: [any CapabilityRequest] = [imageRequest, videoRequest]
        for request in requests {
            do {
                _ = try await engine.run(request)
                XCTFail("\(request.capability): expected workloadExceedsDeclaredCeiling")
            } catch let error as EngineError {
                guard case .workloadExceedsDeclaredCeiling(let package, let axis, let requested,
                                                          let ceiling) = error else {
                    XCTFail("\(request.capability): unexpected engine error \(error)")
                    continue
                }
                XCTAssertEqual(package, id)
                XCTAssertEqual(axis, .visualTokens)
                XCTAssertEqual(requested, 16384)
                XCTAssertEqual(ceiling, 8192)
            }
        }
        let resident = await engine.residentPackages
        XCTAssertNil(resident[id], "the refusal must land before anything becomes resident")
    }

    /// The engine resolves the LANE pair over the quant-keyed one, maps every request to the
    /// budget, and answers the workload question from the same declaration admission enforces.
    func testEngineResolvesTheLaneAndAnswersTheWorkloadQuestion() async throws {
        let engine = MLXServeEngine()
        let id = try await engine.register(
            MageVLPackage.registration, configuration: MageVLConfiguration(quant: .int8))

        let declared = try await engine.declaredActivationScaling(.videoAnalysis, package: id)
        XCTAssertEqual(declared, MageVLFootprint.lane(tokens: 4096).scaling)
        XCTAssertEqual(declared?.measuredCeiling, 4096, "the lane's ceiling, not the manifest's")
        let videoUnits = try await engine.workloadUnits(for: videoRequest, package: id)
        let imageUnits = try await engine.workloadUnits(for: imageRequest, package: id)
        XCTAssertEqual(videoUnits, 4096)
        XCTAssertEqual(imageUnits, 4096)

        // Inside the ceiling: the shipped default's own reserve.
        let inside = try await engine.machineFitAdvisory(.videoAnalysis, package: id,
                                                         workload: 4096)
        let fit = try XCTUnwrap(inside.workload)
        XCTAssertTrue(fit.withinCeiling)
        XCTAssertEqual(fit.projectedActivationBytes, 6_500_000_000)
        XCTAssertEqual(fit.reservedActivationBytes, 6_500_000_000)

        // Beyond this registration's ceiling the answer is "does not fit" whatever the machine
        // has — the engine would refuse that run — and the extrapolation rides along.
        let beyond = try await engine.machineFitAdvisory(.videoAnalysis, package: id,
                                                         workload: 8192)
        XCTAssertEqual(beyond.workload?.withinCeiling, false)
        XCTAssertFalse(beyond.fits)
        XCTAssertTrue(beyond.message.contains("exceeds the declared measured ceiling"),
                      beyond.message)
    }
}
