import CoreGraphics
import Foundation
import ImageIO
import MageVLMLX
import MLX

// Live gates live here, not XCTest: the SPM test product's metallib is unreliable for GPU work,
// and a quantized forward under a CPU pin silently grinds for hours rather than erroring.

func loadRGB8(_ url: URL) -> (rgb: [UInt8], width: Int, height: Int)? {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
    let w = cg.width, h = cg.height
    var raw = [UInt8](repeating: 0, count: h * w * 4)
    raw.withUnsafeMutableBytes { buf in
        // NOTE: CoreGraphics is used only to DECODE to RGB8 here. The resample that follows is
        // PILResize — using CGContext to scale is the documented Mage-Flow trap (cos 0.93).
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

let args = CommandLine.arguments

if args.contains("--positions") {
    let grid = [(t: 1, h: 128, w: 64)]
    let p = PatchPositions.forGrid(grid, spatialMergeSize: 2)
    print("positions \(p.shape) tokens \(PatchPositions.tokenCount(grid, spatialMergeSize: 2))")
    print("head:", Array(p.asArray(Int32.self).prefix(12)))

} else if let i = args.firstIndex(of: "--preprocess"), args.count > i + 2 {
    // Reproduce the reference processor's pixel_values for an image and dump them raw, so the
    // Python side can diff against what `AutoProcessor` actually emitted. This verifies the whole
    // preprocessing path — smart-resize, PIL bicubic, normalisation, 2x2 patchify — BEFORE any
    // model weight is involved.
    let imageURL = URL(fileURLWithPath: args[i + 1])
    let outURL = URL(fileURLWithPath: args[i + 2])
    guard let (rgb, w, h) = loadRGB8(imageURL) else {
        FileHandle.standardError.write("cannot decode \(imageURL.path)\n".data(using: .utf8)!)
        exit(1)
    }
    let proc = MageVLImageProcessor()
    let (pixels, grid) = proc.preprocess(rgb: rgb, width: w, height: h)
    eval(pixels)
    print("source \(w)x\(h) -> grid t=\(grid.t) h=\(grid.h) w=\(grid.w) "
          + "patches=\(grid.t * grid.h * grid.w) pixelValues=\(pixels.shape)")
    let floats = pixels.asType(.float32).asArray(Float.self)
    floats.withUnsafeBufferPointer { buf in
        try? Data(buffer: buf).write(to: outURL)
    }
    print("wrote \(floats.count) float32 to \(outURL.path)")

} else if let i = args.firstIndex(of: "--preprocess-raw"), args.count > i + 4 {
    // Same as --preprocess but takes ALREADY-DECODED RGB8, so the JPEG decoder is removed from
    // the comparison. If Swift-vs-Python agrees here and not on --preprocess, the divergence is
    // the decoder (CoreGraphics vs PIL), not the resample or the patchify.
    let rawURL = URL(fileURLWithPath: args[i + 1])
    let w = Int(args[i + 2])!, h = Int(args[i + 3])!
    let outURL = URL(fileURLWithPath: args[i + 4])
    let data = try! Data(contentsOf: rawURL)
    let rgb = [UInt8](data)
    guard rgb.count == w * h * 3 else {
        FileHandle.standardError.write("expected \(w*h*3) bytes, got \(rgb.count)\n".data(using: .utf8)!)
        exit(1)
    }
    let proc = MageVLImageProcessor()
    let (pixels, grid) = proc.preprocess(rgb: rgb, width: w, height: h)
    eval(pixels)
    print("raw \(w)x\(h) -> grid h=\(grid.h) w=\(grid.w) pixelValues=\(pixels.shape)")
    let floats = pixels.asType(.float32).asArray(Float.self)
    floats.withUnsafeBufferPointer { buf in try? Data(buffer: buf).write(to: outURL) }
    print("wrote \(floats.count) float32")

} else if let i = args.firstIndex(of: "--decode"), args.count > i + 2 {
    // Dump CoreGraphics' decoded RGB8 so it can be diffed against libjpeg/PIL at 8-bit level.
    guard let (rgb, w, h) = loadRGB8(URL(fileURLWithPath: args[i + 1])) else { exit(1) }
    print("decoded \(w)x\(h) -> \(rgb.count) bytes")
    rgb.withUnsafeBufferPointer { buf in
        try? Data(buffer: buf).write(to: URL(fileURLWithPath: args[i + 2]))
    }

} else if let i = args.firstIndex(of: "--answer"), args.count > i + 2 {
    // The e2e gate: image + question -> answer, straight through the core. This is the Swift
    // counterpart of the Python port's 48/48 greedy-token match, so the two can be diffed.
    let modelDir = URL(fileURLWithPath: args[i + 1])
    let imageURL = URL(fileURLWithPath: args[i + 2])
    let question = args.count > i + 3 ? args[i + 3] : "Describe this image in detail."
    let maxTokens = args.firstIndex(of: "--max-tokens").map { Int(args[$0 + 1])! } ?? 48

    guard let (rgb, w, h) = loadRGB8(imageURL) else {
        FileHandle.standardError.write("cannot decode image\n".data(using: .utf8)!); exit(1)
    }

    let t0 = Date()
    let config = try MageVLConfig.load(from: modelDir.appendingPathComponent("config.json"))
    let model = MageVL(config)
    try model.loadWeights(from: modelDir)
    print(String(format: "[LOAD] %.2fs", Date().timeIntervalSince(t0)))

    let proc = MageVLImageProcessor()
    let (pixels, grid) = proc.preprocess(rgb: rgb, width: w, height: h)
    let tok = try await MageVLTokenizer(directory: modelDir)
    let prompt = MageVLPrompt.render(
        question: question, imageGrids: [grid],
        spatialMergeSize: config.visionConfig.spatialMergeSize)
    let ids = tok.encode(prompt)
    print("grid t=\(grid.t) h=\(grid.h) w=\(grid.w) · imageTokens="
          + "\(MageVLPrompt.tokenCount(for: grid, spatialMergeSize: config.visionConfig.spatialMergeSize))"
          + " · promptTokens=\(ids.count)")

    let r = try model.generate(
        inputIds: MLXArray(ids.map { Int32($0) }, [1, ids.count]),
        pixelValues: pixels, grid: [grid], maxTokens: maxTokens, eosIds: tok.eosIds)
    print(String(format: "[RUN] prompt=%d prefill=%.2fs decode=%.2fs %.1f tok/s",
                 r.promptTokens, r.prefillSeconds, r.decodeSeconds, r.tokensPerSecond))
    print("tokens:", r.tokens)
    print("answer:", tok.decode(r.tokens))

} else if let i = args.firstIndex(of: "--answer-video"), args.count > i + 2 {
    let modelDir = URL(fileURLWithPath: args[i + 1])
    let videoURL = URL(fileURLWithPath: args[i + 2])
    let question = args.count > i + 3 && !args[i + 3].hasPrefix("--") ? args[i + 3] : "Describe this video."
    let frames = args.firstIndex(of: "--frames").map { Int(args[$0 + 1])! } ?? 16
    let maxTokens = args.firstIndex(of: "--max-tokens").map { Int(args[$0 + 1])! } ?? 64

    let t0 = Date()
    let config = try MageVLConfig.load(from: modelDir.appendingPathComponent("config.json"))
    let model = MageVL(config)
    try model.loadWeights(from: modelDir)
    print(String(format: "[LOAD] %.2fs", Date().timeIntervalSince(t0)))

    let sampler = MageVLVideoSampler()
    let t1 = Date()
    let sampled = try await sampler.sample(url: videoURL, count: frames)
    let budget = args.firstIndex(of: "--budget").map { Int(args[$0 + 1])! } ?? 4096
    let proc = MageVLImageProcessor().budgeted(tokenBudget: budget, frames: sampled.count)
    let (pixels, grid) = proc.preprocessFrames(sampled)
    print(String(format: "[SAMPLE] %d frames in %.2fs -> grid t=%d h=%d w=%d patches=%d",
                 sampled.count, Date().timeIntervalSince(t1), grid.t, grid.h, grid.w,
                 grid.t * grid.h * grid.w))

    let tok = try await MageVLTokenizer(directory: modelDir)
    let prompt = MageVLPrompt.renderVideo(
        question: question, grid: grid, frameSeconds: sampled.map(\.seconds),
        spatialMergeSize: config.visionConfig.spatialMergeSize)
    let ids = tok.encode(prompt)
    print("imageTokens=\(PatchPositions.tokenCount([grid], spatialMergeSize: config.visionConfig.spatialMergeSize)) promptTokens=\(ids.count)")

    let r = try model.generate(
        inputIds: MLXArray(ids.map { Int32($0) }, [1, ids.count]),
        pixelValues: pixels, grid: [grid], maxTokens: maxTokens, eosIds: tok.eosIds)
    print(String(format: "[RUN] prefill=%.2fs decode=%.2fs %.1f tok/s",
                 r.prefillSeconds, r.decodeSeconds, r.tokensPerSecond))
    print("answer:", tok.decode(r.tokens))

} else if let i = args.firstIndex(of: "--mem-bench"), args.count > i + 2 {
    // ONE declarable number per process. Run this separately for image and for video; do not
    // fold them into one invocation, or the first scenario inflates the second's floor.
    let modelDir = URL(fileURLWithPath: args[i + 1])
    let mediaURL = URL(fileURLWithPath: args[i + 2])
    let isVideo = mediaURL.pathExtension.lowercased() == "mp4" || mediaURL.pathExtension.lowercased() == "mov"
    let frames = args.firstIndex(of: "--frames").map { Int(args[$0 + 1])! } ?? 16

    let base = Footprint.physicalBytes()
    let config = try MageVLConfig.load(from: modelDir.appendingPathComponent("config.json"))
    let model = MageVL(config)
    try model.loadWeights(from: modelDir)
    // POST-LOAD, pre-run: this is the resident floor. Reading it after a run is the documented
    // mis-measurement that over-declared a fleet package 2.6x.
    let floor = Footprint.physicalBytes()

    let tok = try await MageVLTokenizer(directory: modelDir)
    let proc = MageVLImageProcessor()
    let ids: [Int]
    let pixels: MLXArray
    let grid: (t: Int, h: Int, w: Int)
    if isVideo {
        let sampled = try await MageVLVideoSampler().sample(url: mediaURL, count: frames)
        (pixels, grid) = proc.preprocessFrames(sampled)
        ids = tok.encode(MageVLPrompt.renderVideo(
            question: "Describe this video.", grid: grid, frameSeconds: sampled.map(\.seconds),
            spatialMergeSize: config.visionConfig.spatialMergeSize))
    } else {
        guard let (rgb, w, h) = loadRGB8(mediaURL) else { exit(1) }
        (pixels, grid) = proc.preprocess(rgb: rgb, width: w, height: h)
        ids = tok.encode(MageVLPrompt.render(
            question: "Describe this image in detail.", imageGrids: [grid],
            spatialMergeSize: config.visionConfig.spatialMergeSize))
    }

    let r = try model.generate(
        inputIds: MLXArray(ids.map { Int32($0) }, [1, ids.count]),
        pixelValues: pixels, grid: [grid], maxTokens: 32, eosIds: tok.eosIds)
    let peak = Footprint.physicalBytes()

    print(String(format:
        "[MEM] mode=%@ patches=%d promptTokens=%d base=%.2fGB floor=%.2fGB peak=%.2fGB activation=%.2fGB mlxPeak=%.2fGB decode=%.1f tok/s",
        isVideo ? "video" : "image", grid.t * grid.h * grid.w, ids.count,
        Footprint.gb(base), Footprint.gb(floor), Footprint.gb(peak),
        Footprint.gb(peak &- floor), Double(GPU.peakMemory) / 1_073_741_824, r.tokensPerSecond))

} else {
    print("usage: magevl-gate --positions | --preprocess <image> <out.f32> | --preprocess-raw <rgb8> <w> <h> <out.f32> | --decode <image> <out.bin> | --answer <modelDir> <image> [question] [--max-tokens N]")
}
