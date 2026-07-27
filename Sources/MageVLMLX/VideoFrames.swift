import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import MLX

/// Uniform frame sampling for the `videoAnalysis` path.
///
/// Deliberately uniform, deliberately first: Mage-VL's differentiator is codec-derived selection,
/// but Stage 0 measured that selector's *agreement with the codec* (+0.037 IoU over a persistence
/// baseline) and **not** its effect on answers. Shipping uniform sampling first gives the
/// instrument needed to settle that — run the same clip both ways and compare the answers.
public struct MageVLVideoSampler: Sendable {

    public struct Frame: Sendable {
        public let rgb: [UInt8]
        public let width: Int
        public let height: Int
        public let seconds: Double
    }

    public init() {}

    /// Decode `count` frames spread evenly across the asset.
    ///
    /// The `Video` artifact carries bytes, not a URL, so it lands in a temp file first —
    /// `AVURLAsset` is the only reliable reader for arbitrary mp4/mov data.
    public func sample(
        data: Data, fileExtension: String, count: Int
    ) async throws -> [Frame] {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("magevl-\(UUID().uuidString).\(fileExtension)")
        try data.write(to: tmp)
        defer { try? FileManager.default.removeItem(at: tmp) }
        return try await sample(url: tmp, count: count)
    }

    public func sample(url: URL, count: Int) async throws -> [Frame] {
        let asset = AVURLAsset(url: url)
        let duration = try await asset.load(.duration)
        let seconds = CMTimeGetSeconds(duration)

        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        // Exact sampling: the default tolerances snap to the nearest sync frame, which on a long
        // GOP can collapse several requested timestamps onto the SAME picture — silently
        // reducing temporal coverage while the tensor shapes still look right.
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero

        let n = max(1, count)
        var frames: [Frame] = []
        frames.reserveCapacity(n)

        for i in 0 ..< n {
            // Midpoints of n equal buckets — avoids sampling the very first and last frames,
            // which are often black or a fade.
            let t = seconds * (Double(i) + 0.5) / Double(n)
            let time = CMTime(seconds: t, preferredTimescale: 600)
            let (cg, actual) = try await generator.image(at: time)
            guard let rgb = Self.rgb8(from: cg) else { continue }
            frames.append(
                Frame(rgb: rgb.pixels, width: rgb.width, height: rgb.height,
                      seconds: CMTimeGetSeconds(actual)))
        }
        return frames
    }

    static func rgb8(from cg: CGImage) -> (pixels: [UInt8], width: Int, height: Int)? {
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

extension MageVLImageProcessor {

    /// Per-frame pixel ceiling that keeps `frames` frames inside `tokenBudget` merged tokens.
    ///
    /// One merged token covers `patch² · merge²` pixels (16²·2² = 1024), so
    ///     pixelsPerFrame = (tokenBudget / frames) · patch² · merge²
    ///
    /// Sanity check against upstream's own recipe: budget 4096 over 64 frames gives 64 tokens and
    /// 65,536 px per frame — **256×256, exactly the "64 frames at resolution 256, 4096-token
    /// budget" the Mage-ViT card describes.** The formula reproducing the reference recipe is the
    /// reason to trust it rather than the arithmetic looking plausible.
    public func maxPixelsPerFrame(tokenBudget: Int, frames: Int) -> Int {
        let perFrame = max(1, tokenBudget / max(1, frames))
        return perFrame * patchSize * patchSize * mergeSize * mergeSize
    }

    /// A processor configured to hold `frames` frames inside `tokenBudget`.
    ///
    /// Trading resolution for temporal coverage is upstream's own lever, not an invention: a
    /// fixed frame count blows the budget on a large clip (32 frames of 960×540 is 4x the trained
    /// budget and a measured 52 GB peak), while a fixed resolution blows it on a long one.
    public func budgeted(tokenBudget: Int, frames: Int) -> MageVLImageProcessor {
        MageVLImageProcessor(
            patchSize: patchSize, mergeSize: mergeSize, temporalPatchSize: temporalPatchSize,
            minPixels: minPixels,
            maxPixels: min(maxPixels, maxPixelsPerFrame(tokenBudget: tokenBudget, frames: frames)),
            mean: mean, std: std)
    }

    /// Preprocess a frame sequence into ONE grid of `t = frames.count`.
    ///
    /// A single grid, not one per frame: the encoder's attention is block-diagonal over
    /// `frame_windows_size` (4) frames, and `buildCuSeqlens` only produces those windows when it
    /// is handed a grid with t > 1. Per-frame grids would silently degrade to full attention
    /// within each frame and none across them — the temporal modelling would simply be absent.
    ///
    /// Every frame is resized to the SAME (h, w), computed once, because the grid is shared.
    public func preprocessFrames(
        _ frames: [MageVLVideoSampler.Frame]
    ) -> (pixelValues: MLXArray, grid: (t: Int, h: Int, w: Int)) {
        precondition(!frames.isEmpty, "no frames")
        let (rh, rw) = smartResize(height: frames[0].height, width: frames[0].width)
        var perFrame: [MLXArray] = []
        perFrame.reserveCapacity(frames.count)

        for f in frames {
            let resized = PILResize.resize(
                rgb: f.rgb, width: f.width, height: f.height, outWidth: rw, outHeight: rh)
            let c = 3, plane = rh * rw
            var chw = [Float](repeating: 0, count: c * plane)
            for i in 0 ..< plane {
                let p = i * 3
                for ch in 0 ..< c {
                    chw[ch * plane + i] = (Float(resized[p + ch]) / 255 - mean[ch]) / std[ch]
                }
            }
            let ps = patchSize, ms = mergeSize
            let gh = rh / ps, gw = rw / ps
            var img = MLXArray(chw, [1, 1, 1, c, gh / ms, ms, ps, gw / ms, ms, ps])
            img = img.transposed(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
            perFrame.append(img.reshaped([gh * gw, c * ps * ps]))
        }

        // t-major concatenation — the order `PatchPositions.forGrid` assumes.
        let gh = rh / patchSize, gw = rw / patchSize
        return (concatenated(perFrame, axis: 0), (t: frames.count, h: gh, w: gw))
    }
}

extension MageVLPrompt {
    /// Video prompt: one timestamped vision block per frame, exactly as
    /// `processing_mage_vl._expand_video_block_for_frames` builds it —
    /// `<X.X seconds><|vision_start|><|image_pad|>*n<|vision_end|>` concatenated, no separators.
    public static func renderVideo(
        question: String,
        grid: (t: Int, h: Int, w: Int),
        frameSeconds: [Double],
        spatialMergeSize: Int = 2,
        system: String = defaultSystem,
        addGenerationPrompt: Bool = true
    ) -> String {
        let perFrame = (grid.h * grid.w) / (spatialMergeSize * spatialMergeSize)
        var s = "\(imStart)system\n\(system)\(imEnd)\n\(imStart)user\n"
        for sec in frameSeconds {
            s += String(format: "<%.1f seconds>", sec)
            s += visionStart + String(repeating: imagePad, count: perFrame) + visionEnd
        }
        s += question + imEnd + "\n"
        if addGenerationPrompt { s += "\(imStart)assistant\n" }
        return s
    }
}
