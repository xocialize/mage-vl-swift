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
                // MEASURED on M5 Max, Release, ONE PROCESS PER NUMBER, floor read POST-LOAD, at
                // the SHIPPED DEFAULTS (`visualTokenBudget` 4096, `frameCount` 16) via
                // `magevl-gate --mem-bench`:
                //
                //   quant  mode        patches  visualTok  floor    peak      activation
                //   bf16   image         8,192      2,048  8.85 GB  11.70 GB    2.85 GB
                //   bf16   video 16f    16,128      4,032  8.85 GB  14.63 GB    5.77 GB
                //   int8   image         8,192      2,048  5.00 GB   8.01 GB    3.00 GB
                //   int8   video 16f    16,128      4,032  5.00 GB  10.80 GB    5.79 GB
                //   int8   video 32f    15,360      3,840  5.00 GB  10.58 GB    5.57 GB
                //
                // Floors are stable per quant across every mode — that consistency is the check
                // that the measurement is sound. Activation is essentially identical across quants
                // (5.77 vs 5.79) because activations do not quantize; it is dominated by LLM
                // prefill, QUADRATIC in visual tokens, while vision attention is only linear
                // (windowed over 4-frame groups). 32 frames costs slightly LESS than 16 at a fixed
                // budget, because per-frame resolution drops to compensate — the BUDGET is the
                // memory lever, not the frame count.
                //
                // These figures REPLACE a 14.16 GB activation that was declared through v0.2.0.
                // That number was never wrong — it was measured at 32,640 patches, before video
                // resolution was derived from `visualTokenBudget`, and simply never re-measured
                // when the default changed. Confirmed by reproducing it exactly: this same bench
                // at `--budget 8192` gives 32,640 patches and 14.19 GB. The lesson is that ANY
                // change to how much work a request does invalidates the declared footprint.
                //
                // ⚠️ THE DECLARATION DESCRIBES THE DEFAULT CONFIGURATION. `visualTokenBudget` is
                // caller-settable and is NOT bounded by this manifest: at 8192 the activation is a
                // measured 14.19 GB, well past what the governor reserves here, so a caller who
                // raises it can be admitted and then exceed the reserve. Raising the default, or
                // clamping the budget to what is declared, is tracked as follow-up work.
                footprints: [
                    QuantFootprint(
                        quant: .bf16,
                        residentBytes: 9_500_000_000,
                        peakActivationBytes: 6_500_000_000),
                    QuantFootprint(
                        quant: .int8,
                        residentBytes: 5_200_000_000,
                        peakActivationBytes: 6_500_000_000),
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
