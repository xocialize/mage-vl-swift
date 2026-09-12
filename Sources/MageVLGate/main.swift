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
    // MUST mirror `MageVLConfiguration`'s defaults AND be applied the way `run()` applies them.
    // This bench used to call `preprocessFrames` directly while the package called `.budgeted(...)`
    // first, so it measured an unbudgeted path production never takes — 32,640 patches instead of
    // 16,128 — and that reading is what over-declared `peakActivationBytes` ~3x. A bench that does
    // not walk the production path is worse than none: it yields a number that looks measured.
    let memBudget = args.firstIndex(of: "--budget").map { Int(args[$0 + 1])! } ?? 4096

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
        (pixels, grid) = proc.budgeted(tokenBudget: memBudget, frames: sampled.count)
            .preprocessFrames(sampled)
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
        "[MEM] mode=%@ frames=%d budget=%d patches=%d visualTokens=%d promptTokens=%d base=%.2fGB floor=%.2fGB peak=%.2fGB activation=%.2fGB mlxPeak=%.2fGB decode=%.1f tok/s",
        isVideo ? "video" : "image", isVideo ? frames : 1, isVideo ? memBudget : 0,
        grid.t * grid.h * grid.w,
        PatchPositions.tokenCount([grid], spatialMergeSize: config.visionConfig.spatialMergeSize),
        ids.count,
        Footprint.gb(base), Footprint.gb(floor), Footprint.gb(peak),
        Footprint.gb(peak &- floor), Double(Memory.peakMemory) / 1_073_741_824, r.tokensPerSecond))
    // The line above is the historical format and its GB column is GiB (`Footprint.gb` divides by
    // 1024^3). The manifest declares BYTES and the engine's own logs divide by 1e9, so the figure a
    // declaration is written from is THIS line. The registry row's "14.19 GB" was read off the GiB
    // column: re-measured 2026-09-12 it is 15,237,497,360 bytes, and the two resident floors that
    // were transcribed the same way (9.5e9 / 5.2e9) both sat below what was measured (9.507e9 /
    // 5.372e9). Never transcribe the GiB column into a manifest.
    print(String(format:
        "[MEM-BYTES] floorBytes=%llu peakBytes=%llu activationBytes=%llu (decimal: floor %.3f GB · peak %.3f GB · activation %.3f GB)",
        floor, peak, peak &- floor,
        Double(floor) / 1e9, Double(peak) / 1e9, Double(peak &- floor) / 1e9))

} else if let i = args.firstIndex(of: "--select-ablation"), args.count > i + 2 {
    // THE Stage-0 question, finally askable: does codec-free patch selection change the ANSWER?
    // Stage 0 could only measure agreement WITH the codec (+0.037 selection IoU over a
    // persistence baseline). Agreement is a proxy; this compares model outputs.
    //
    // Three arms on identical frames, identical budget:
    //   dense    — every patch (no selection): the upper bound
    //   motion   — blocks ranked by inter-frame motion magnitude (the codec-free substitute)
    //   uniform  — blocks ranked by a fixed pattern: the CONTROL that says whether the ranking
    //              matters at all, or whether any budget-respecting subset would do
    let modelDir = URL(fileURLWithPath: args[i + 1])
    let videoURL = URL(fileURLWithPath: args[i + 2])
    let question = args.count > i + 3 && !args[i + 3].hasPrefix("--") ? args[i + 3] : "Describe this video."
    let frames = args.firstIndex(of: "--frames").map { Int(args[$0 + 1])! } ?? 16
    let budget = args.firstIndex(of: "--budget").map { Int(args[$0 + 1])! } ?? 1024
    let maxTokens = args.firstIndex(of: "--max-tokens").map { Int(args[$0 + 1])! } ?? 40

    let config = try MageVLConfig.load(from: modelDir.appendingPathComponent("config.json"))
    let model = MageVL(config)
    try model.loadWeights(from: modelDir)
    let tok = try await MageVLTokenizer(directory: modelDir)
    let merge = config.visionConfig.spatialMergeSize

    let sampled = try await MageVLVideoSampler().sample(url: videoURL, count: frames)
    let proc = MageVLImageProcessor().budgeted(tokenBudget: 4096, frames: sampled.count)
    let (pixels, grid) = proc.preprocessFrames(sampled)
    let positions = PatchPositions.forGrid([grid], spatialMergeSize: merge)
    let blocksPerFrame = (grid.h / merge) * (grid.w / merge)
    print("grid t=\(grid.t) h=\(grid.h) w=\(grid.w) · blocks/frame=\(blocksPerFrame) "
          + "· dense tokens=\(grid.t * blocksPerFrame) · budget=\(budget)")

    // Motion magnitude: |frame_t - frame_{t-1}| on the decoded luma, at grid resolution.
    // Deliberately the cheapest possible motion proxy — if the RANKING matters, even this should
    // separate from the uniform control; if it does not, a better flow field will not save it.
    var mag = [Float](repeating: 0, count: grid.t * grid.h * grid.w)
    for t in 0 ..< sampled.count {
        let cur = sampled[t], prev = sampled[max(0, t - 1)]
        for by in 0 ..< grid.h {
            for bx in 0 ..< grid.w {
                let sy = by * cur.height / grid.h, sx = bx * cur.width / grid.w
                let o = (sy * cur.width + sx) * 3
                var d: Float = 0
                for c in 0 ..< 3 { d += abs(Float(cur.rgb[o + c]) - Float(prev.rgb[o + c])) }
                mag[t * grid.h * grid.w + by * grid.w + bx] = d / 3
            }
        }
    }
    let motionScores = PatchSelection.blockScores(
        magnitude: mag, mapHeight: grid.h, mapWidth: grid.w, grid: grid, spatialMergeSize: merge)
    let uniformScores = (0 ..< motionScores.count).map { Float(($0 * 7919) % 1000) / 1000 }

    func run(_ label: String, keep: [Int]?) throws {
        let (px, pos) = keep.map { PatchSelection.apply(pixelValues: pixels, positions: positions, keeping: $0) }
            ?? (pixels, positions)
        let tokens = px.dim(0) / (merge * merge)
        let text = MageVLPrompt.renderVideo(
            question: question, grid: grid, frameSeconds: sampled.map(\.seconds),
            spatialMergeSize: merge)
        // The prompt's image-pad count must match the KEPT token count, or the seam throws.
        let padded = text.replacingOccurrences(
            of: String(repeating: MageVLPrompt.imagePad, count: blocksPerFrame),
            with: String(repeating: MageVLPrompt.imagePad, count: tokens / grid.t))
        let ids = tok.encode(padded)
        let t0 = Date()
        let r = try model.generateWithPositions(
            inputIds: MLXArray(ids.map { Int32($0) }, [1, ids.count]),
            pixelValues: px, positions: pos, grid: grid,
            maxTokens: maxTokens, eosIds: tok.eosIds)
        print(String(format: "  %-8@ tokens=%5d  %.2fs  %@", label as NSString, tokens,
                     Date().timeIntervalSince(t0), tok.decode(r.tokens) as NSString))
    }

    // How much of the budget is actually RANKED? The anchor frame is kept wholesale by both
    // ranked arms, so at a tight budget it can consume nearly everything and the arms differ in
    // a handful of tokens — an agreement that means nothing. --no-anchor sets anchorFrames to 0
    // so 100% of the budget is ranked, which is the only clean test of whether ranking matters.
    let anchors = args.contains("--no-anchor") ? 0 : 1
    let anchorTokens = anchors * blocksPerFrame
    let ranked = max(0, budget - anchorTokens)
    print(String(format: "\nARMS (identical frames, budget=%d: %d anchor + %d RANKED = %.0f%% ranked)",
                 budget, min(anchorTokens, budget), ranked, 100.0 * Double(ranked) / Double(budget)))
    try run("dense", keep: nil)
    try run("motion", keep: PatchSelection.keep(
        blockScores: motionScores, grid: grid, spatialMergeSize: merge, tokenBudget: budget,
        anchorFrames: anchors))
    try run("uniform", keep: PatchSelection.keep(
        blockScores: uniformScores, grid: grid, spatialMergeSize: merge, tokenBudget: budget,
        anchorFrames: anchors))

} else if args.contains("--nax-probe") {
    // NAX split-K GEMM probe (mlx#3797, fixed by #3810). On mlx-swift <= 0.31.6 with
    // MLX_METAL_JIT=ON, a HALF-PRECISION matmul inside the window
    //     M*N >= 2048^2   AND   K >= 10240   AND   K >= 3*max(M,N)
    // returns garbage/NaN on M5-class GPUs. This stranded three ports as "mystery bf16
    // instability" before it was recognised as one kernel bug.
    //
    // Probe by CONSTRUCTION, not by version number: run shapes inside and outside the window in
    // bf16 and compare against an fp32 reference of the same data.
    func probe(_ label: String, _ M: Int, _ N: Int, _ K: Int) {
        let inWindow = (M * N >= 2048 * 2048) && K >= 10240 && K >= 3 * max(M, N)
        // Deterministic pseudo-random (LCG) — reproducible, and avoids pulling MLXRandom into
        // this target. A constant matrix would not exercise the accumulator the way real data does.
        func lcg(_ n: Int, _ seed: UInt64) -> [Float] {
            var x = seed
            return (0 ..< n).map { _ in
                x = x &* 6364136223846793005 &+ 1442695040888963407
                return (Float(x >> 40) / Float(1 << 24) - 0.5) * 0.04
            }
        }
        let a32 = MLXArray(lcg(M * K, 1), [M, K])
        let b32 = MLXArray(lcg(K * N, 2), [K, N])
        let ref = matmul(a32, b32)
        let got = matmul(a32.asType(.bfloat16), b32.asType(.bfloat16)).asType(.float32)
        eval(ref, got)
        let diff = abs(ref - got).max().item(Float.self)
        let scale = max(abs(ref).max().item(Float.self), 1e-9)
        let rel = diff / scale
        let nan = !(got .== got).all().item(Bool.self)  // NaN != NaN
        // String(format:) with bare Swift Strings for %@ misaligns varargs — it printed the
        // verdict in the nan column and nearly reported a live bug from clean data.
        // Interpolation instead.
        let verdict = (nan || rel > 0.25) ? "*** GARBAGE — NAX BUG LIVE ***" : "ok"
        let relStr = String(format: "%.5f", Double(rel))
        let pad = label.padding(toLength: 26, withPad: " ", startingAt: 0)
        print("  \(pad) M=\(M) N=\(N) K=\(K)  window=\(inWindow ? "IN " : "out")  "
              + "rel=\(relStr) nan=\(nan ? "yes" : "no")  \(verdict)")
    }
    print("NAX split-K probe (mlx-swift resolved 0.31.6 — the last AFFECTED version):")
    probe("classic trigger", 2048, 2048, 12288)
    probe("wider K", 2048, 2048, 16384)
    probe("Mage-VL text down_proj", 8192, 2560, 9728)
    probe("Mage-VL ViT fc2", 16128, 1024, 4096)
    probe("Mage-VL lm_head", 1, 151936, 2560)

} else {
    print("usage: magevl-gate --positions | --preprocess <image> <out.f32> | --preprocess-raw <rgb8> <w> <h> <out.f32> | --decode <image> <out.bin> | --answer <modelDir> <image> [question] [--max-tokens N]")
}
