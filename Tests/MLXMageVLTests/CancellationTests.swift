// CAN gate — Mage-VL through the engine's cancellation conformance (offline, no MLX kernels).
//
// Posture of record: Mage-VL is a LONG-RUN package on both surfaces. A video request samples
// frames, runs a 24-layer ViT over up to 4096 visual tokens, then autoregresses up to 512
// tokens — the measured 16-frame case is ~8 s of compute. The natural checkpoint is per
// generated token, and that is where `MageVL.generate`'s `onToken` fires. There is no
// sub-second exemption available here and claiming one would be dishonest.

import Foundation
import MLXServeConformance
import MLXToolKit
import XCTest

@testable import MLXMageVL

final class CancellationTests: XCTestCase {

    /// CAN-1/2 — the entry checkpoint is the FIRST act of `run()`, so a pre-cancelled task throws
    /// before `notLoaded` validation, before image decode, before any weight is touched.
    /// Construction is cheap (C13), so this is offline-safe.
    func testCANGatePreCancelledImageRun() async {
        let package = MageVLPackage(configuration: MageVLConfiguration())
        let report = await CancellationConformance.checkRun(
            package: package,
            request: ImageAnalysisRequest(
                image: Image(format: .png, data: Data()), prompt: "describe"))
        XCTAssertTrue(report.passed, report.summary)
    }

    func testCANGatePreCancelledVideoRun() async {
        let package = MageVLPackage(configuration: MageVLConfiguration())
        let report = await CancellationConformance.checkRun(
            package: package,
            request: VideoAnalysisRequest(
                video: Video(format: .mp4, data: Data()), prompt: "describe"))
        XCTAssertTrue(report.passed, report.summary)
    }

    /// CAN-3 — cadence declaration. Long-run IS implied here, and that is correct.
    func testCANCadenceDeclaration() {
        // NOTE: `videoAnalysis` is NOT in the engine's `longRunCapabilities` set (which lists
        // textToVideo, videoEdit, tts, stt, …). Long-run is implied here by the OTHER route —
        // the declared multi-GB transient. Worth raising with the engine separately: video Q&A
        // is genuinely long-run, and Mage-VL is the capability's first provider, so the omission
        // has simply never been exercised.
        XCTAssertTrue(
            CancellationConformance.longRunImplied(by: MageVLPackage.manifest),
            "a 14.5 GB declared transient over an autoregressive run must imply long-run")

        // Per generated token, in the `generate` phase — that is literally where
        // `MageVL.generate`'s `onToken` closure calls `Task.checkCancellation()`.
        // `reportsRunProgress` is FALSE and stays false until RunProgress is actually wired;
        // claiming it would be the "bare claim" the gate exists to reject.
        let report = CancellationConformance.checkCadence(
            manifest: MageVLPackage.manifest,
            posture: .cadence([
                .init(phase: .generate, unit: .token, reportsRunProgress: false)
            ]))
        XCTAssertTrue(report.passed, report.summary)
    }
}
