import CoreGraphics
import Foundation
import Hub
import ImageIO
import MageVLMLX
import MLX
import MLXNN
import MLXToolKit

public enum MageVLPackageError: Error, CustomStringConvertible {
    case notImplemented(String)
    case imageDecodeFailed(String)
    case videoDecodeFailed(String)

    public var description: String {
        switch self {
        case .notImplemented(let what): "Mage-VL: \(what) is not wired yet"
        case .imageDecodeFailed(let fmt): "Mage-VL: could not decode \(fmt) image data"
        case .videoDecodeFailed(let why): "Mage-VL: video decode failed — \(why)"
        }
    }
}

/// An MLXEngine package over **microsoft/Mage-VL** (Apache-2.0) — a 4B codec-native multimodal
/// model — serving BOTH `imageAnalysis` and `videoAnalysis`.
///
/// One model, two surfaces, ONE package: licence / requirements / footprint are declared once and
/// `run(_:)` dispatches on `request.capability`. `videoAnalysis` already exists in the capability
/// contract and had **no provider** — this is the first, so no core change was needed.
///
/// The image path is parity-locked through the Python port (seam 2048/2048 exact, greedy 48/48
/// tokens identical to the reference on `dog.jpg`). The video path starts on uniform frame
/// sampling; Mage-VL's codec-native selection is the differentiator but Stage 0 left its
/// downstream effect unmeasured, so it lands later as a mode rather than as the default.
@InferenceActor
public final class MageVLPackage: ModelPackage {
    public typealias Configuration = MageVLConfiguration

    public nonisolated static var manifest: PackageManifest {
        PackageManifest(
            // Both layers Apache-2.0, verified by raw-file fetch on the hub (weights) and the
            // mage_vl README (port code).
            license: LicenseDeclaration(weightLicense: .apache2, portCodeLicense: .apache2),
            provenance: Provenance(
                sourceRepo: MageVLConfiguration.repo, revision: "main", tier: 1),
            requirements: RequirementsManifest(
                // MEASURED on M5 Max, Release, ONE PROCESS PER NUMBER, floor read POST-LOAD, via
                // `magevl-gate --mem-bench` (`phys_footprint`), re-measured 2026-09-12 in BYTES.
                // ⚠️ The gate's historical GB column is GiB (÷1024³); through v0.3.1 those figures
                // were transcribed into this manifest as decimal, which put both resident
                // declarations BELOW the measured floor. Declarations are written from the
                // `[MEM-BYTES]` line now; `MageVLFootprint` is where the byte figures live.
                //
                //   quant  mode         budget  patches  visualTok  floor (B)      peak (B)        activation (B)   (GiB)
                //   bf16   video 16f     4096   16,128      4,032   9,506,561,416  15,702,532,064   6,195,970,648   5.77
                //   bf16   video 16f     8192   32,640      8,160   9,506,233,736  24,714,583,696  15,208,349,960  14.16
                //   int8   video 16f     4096   16,128      4,032   5,372,268,984  11,588,506,760   6,216,237,776   5.79
                //   int8   video 16f     8192   32,640      8,160   5,371,957,736  20,609,455,096  15,237,497,360  14.19
                //   bf16   image (cap)      —   15,484      3,871   9,506,315,680  13,656,956,944   4,150,641,264   3.87
                //   int8   image (cap)      —   15,484      3,871   5,372,416,488   9,615,954,744   4,243,538,256   3.95
                //   (2026-07: image dog.jpg 8,192 patches / 2,048 tok → 2.85 / 3.00 GiB; int8
                //    video 32f @4096 → 15,360 patches / 3,840 tok → 5.57 GiB — same clip, same
                //    harness; the 16f/4096 and 8192 rows above reproduce the July GiB figures
                //    to the hundredth.)
                //
                // Floors are stable per quant across every mode — that consistency is the check
                // that the measurement is sound. Activation is essentially identical across quants
                // (5.77 vs 5.79) because activations do not quantize; it is dominated by LLM
                // prefill, QUADRATIC in visual tokens, while vision attention is only linear
                // (windowed over 4-frame groups). 32 frames costs slightly LESS than 16 at a fixed
                // budget, because per-frame resolution drops to compensate — the BUDGET is the
                // memory lever, not the frame count. The lesson that produced the 8192 row: ANY
                // change to how much work a request does invalidates the declared footprint.
                //
                // ACTIVATION IS A FUNCTION OF THE BUDGET (contract 1.41.0, AB-A-0073). The scalar
                // on each footprint is the activation AT THE MEASURED CEILING (budget 8192), and
                // `activationScaling` is the chord from (0, 0) through that point — prefill is
                // quadratic in visual tokens, so the chord sits on or above every point below the
                // ceiling (rule 1 of `ActivationScaling`) and FIT-2 holds: the scalar covers the
                // model at the ceiling (16.0e9 declared over 15.24e9 measured, the same ~5 %
                // margin class the default lane carries). What admission actually reserves is the LANE pair
                // `MageVLConfiguration` derives from its budget (`FootprintConfigured`): 6.5 GB at
                // the shipped 4096, the chord's value at any budget up to 8192. And because the
                // configuration adopts `WorkloadDeclaring` — the budget IS the workload for every
                // request — a configuration registered above 8192 is refused by the engine BEFORE
                // load (`EngineError.workloadExceedsDeclaredCeiling`). That closes the hazard this
                // block used to carry: a caller raising the budget to 8192 was admitted against
                // 6.5 GB and then needed 15.2 GB. Widening the envelope means measuring it, in
                // `MageVLFootprint`, in the same change.
                footprints: [
                    QuantFootprint(
                        quant: .bf16,
                        residentBytes: MageVLFootprint.residentBytes(for: .bf16),
                        peakActivationBytes: MageVLFootprint.activationBytesAtCeiling,
                        activationScaling: MageVLFootprint.measuredChord),
                    QuantFootprint(
                        quant: .int8,
                        residentBytes: MageVLFootprint.residentBytes(for: .int8),
                        peakActivationBytes: MageVLFootprint.activationBytesAtCeiling,
                        activationScaling: MageVLFootprint.measuredChord),
                ],
                requiredBackends: [.metalGPU],
                os: OSRequirement(minMacOS: SemanticVersion(major: 26, minor: 0, patch: 0)),
                chipFloor: nil
            ),
            specialties: [],
            surfaces: [
                ImageAnalysisContract.descriptor(
                    name: "mage-vl-image",
                    summary: "Answer questions about an image with Mage-VL (4B, codec-native ViT)."
                ),
                VideoAnalysisContract.descriptor(
                    name: "mage-vl-video",
                    summary: "Answer questions about a video with Mage-VL; frames are sampled to a visual token budget."
                ),
            ]
        )
    }

    private let configuration: Configuration
    private var model: MageVL?
    private var tokenizer: MageVLTokenizer?
    private let processor = MageVLImageProcessor()
    private let sampler = MageVLVideoSampler()

    /// Test-facing seam for the engine's INF gate (C14): the loaded graph. `nil` before `load()`,
    /// so an unloaded package reports an empty graph — which INF-1 fails, by design.
    var inferenceModeGraphs: [String: MLXNN.Module?] { ["magevl": model] }

    public nonisolated init(configuration: Configuration) {
        self.configuration = configuration
    }

    public func load() async throws {
        guard model == nil else { return }
        // Engine-executed materialisation (contract 1.24.0): the engine has already put the
        // weights in place by the time load() runs. There is deliberately no package-local
        // WeightMaterializer — the engine executes, load() just loads.
        let hub = configuration.modelsRootDirectory.map { HubApi(downloadBase: $0) } ?? HubApi()
        let source = configuration.weightSources[0]
        let dir = try await hub.snapshot(
            from: Hub.Repo(id: source.repo),
            matching: source.matching ?? ["*"]
        ) { progress, speed in
            WeightDownloadProgress.report(fraction: progress.fractionCompleted, bytesPerSecond: speed)
        }

        let config = try MageVLConfig.load(from: dir.appendingPathComponent("config.json"))
        let m = MageVL(config)
        // `loadWeights` is the C14 choke point and sets inference mode itself — deliberately no
        // `train(false)` here. See `MageVL.loadWeights(from:)`.
        try m.loadWeights(from: dir)
        tokenizer = try await MageVLTokenizer(directory: dir)
        model = m
    }

    public func unload() async {
        model = nil
        tokenizer = nil
        MLX.GPU.clearCache()
    }

    public func run(_ request: any CapabilityRequest) async throws -> any CapabilityResponse {
        // CAN-1: the entry checkpoint is the FIRST act of run(), before notLoaded validation.
        try Task.checkCancellation()
        guard model != nil else { throw PackageError.notLoaded }

        switch request.capability {
        case .imageAnalysis:
            guard let req = request as? ImageAnalysisRequest else {
                throw PackageError.unsupportedCapability(request.capability)
            }
            return ImageAnalysisResponse(text: try answer(image: req.image, prompt: req.prompt))

        case .videoAnalysis:
            guard let req = request as? VideoAnalysisRequest else {
                throw PackageError.unsupportedCapability(request.capability)
            }
            return VideoAnalysisResponse(
                text: try await answer(video: req.video, prompt: req.prompt))

        @unknown default:
            // C12: the capability enum is additive; never switch it exhaustively.
            throw PackageError.unsupportedCapability(request.capability)
        }
    }

    /// Image + question -> text. Gated end-to-end: this path reproduces the PyTorch reference
    /// 48/48 greedy tokens on `examples/dog.jpg` (`magevl-gate --answer`).
    private func answer(image: MLXToolKit.Image, prompt: String) throws -> String {
        guard let model, let tokenizer else { throw PackageError.notLoaded }
        let (rgb, w, h) = try Self.decodeRGB8(image)
        let (pixels, grid) = processor.preprocess(rgb: rgb, width: w, height: h)
        let text = MageVLPrompt.render(
            question: prompt, imageGrids: [grid],
            spatialMergeSize: model.config.visionConfig.spatialMergeSize)
        let ids = tokenizer.encode(text)

        let result = try model.generate(
            inputIds: MLXArray(ids.map { Int32($0) }, [1, ids.count]),
            pixelValues: pixels,
            grid: [grid],
            maxTokens: 512,
            eosIds: tokenizer.eosIds,
            onToken: { _ in
                // CAN-3: per generated token — the natural yield point for a long AR run.
                // Rethrown unchanged so the engine can tell user-cancel from governor-preempt.
                try Task.checkCancellation()
                return true
            })
        return tokenizer.decode(result.tokens)
    }

    /// Video + question -> text. Uniform frame sampling; the codec-native selector lands later
    /// as a mode, once Stage 0's open question (does the substituted signal change ANSWERS?) can
    /// finally be measured — which needs exactly this path to exist first.
    private func answer(video: MLXToolKit.Video, prompt: String) async throws -> String {
        guard let model, let tokenizer else { throw PackageError.notLoaded }
        let frames = try await sampler.sample(
            data: video.data, fileExtension: video.format.rawValue,
            count: configuration.frameCount)
        guard !frames.isEmpty else {
            throw MageVLPackageError.videoDecodeFailed("no frames decoded")
        }
        try Task.checkCancellation()

        // Derive the per-frame resolution from the token budget so a big or long clip cannot
        // silently exceed what the model was trained on — or what the declared footprint covers.
        let budgeted = processor.budgeted(
            tokenBudget: configuration.visualTokenBudget, frames: frames.count)
        let (pixels, grid) = budgeted.preprocessFrames(frames)
        let text = MageVLPrompt.renderVideo(
            question: prompt, grid: grid, frameSeconds: frames.map(\.seconds),
            spatialMergeSize: model.config.visionConfig.spatialMergeSize)
        let ids = tokenizer.encode(text)

        let result = try model.generate(
            inputIds: MLXArray(ids.map { Int32($0) }, [1, ids.count]),
            pixelValues: pixels, grid: [grid], maxTokens: 512, eosIds: tokenizer.eosIds,
            onToken: { _ in
                try Task.checkCancellation()
                return true
            })
        return tokenizer.decode(result.tokens)
    }

    /// Decode a request artifact to interleaved RGB8. CoreGraphics DECODES only — the resample
    /// that follows is PILResize (see ImageProcessor.swift).
    static func decodeRGB8(_ image: MLXToolKit.Image) throws -> ([UInt8], Int, Int) {
        guard let source = CGImageSourceCreateWithData(image.data as CFData, nil),
              let cg = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw MageVLPackageError.imageDecodeFailed(image.format.rawValue)
        }
        let w = cg.width, h = cg.height
        var raw = [UInt8](repeating: 0, count: h * w * 4)
        raw.withUnsafeMutableBytes { buf in
            guard let ctx = CGContext(
                data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8,
                bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        var rgb = [UInt8](repeating: 0, count: h * w * 3)
        for p in 0 ..< (h * w) {
            rgb[p * 3 + 0] = raw[p * 4 + 0]
            rgb[p * 3 + 1] = raw[p * 4 + 1]
            rgb[p * 3 + 2] = raw[p * 4 + 2]
        }
        return (rgb, w, h)
    }
}

extension MageVLPackage {
    /// The author one-liner the engine registers.
    public nonisolated static var registration: PackageRegistration {
        .of(MageVLPackage.self)
    }
}
