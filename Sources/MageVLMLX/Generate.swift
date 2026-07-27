import Foundation
import MLX
import MLXLMCommon

/// Greedy generation for Mage-VL.
///
/// Greedy only, deliberately: the Python port's e2e gate is a greedy 48/48 token match against
/// the reference, and the Swift gate has to compare against the same thing. Sampling knobs can
/// come later, on top of a path that is known to reproduce the reference exactly.
extension MageVL {

    public struct GenerationResult: Sendable {
        public let tokens: [Int]
        public let promptTokens: Int
        public let prefillSeconds: Double
        public let decodeSeconds: Double

        /// Decode throughput — the number that is comparable across packages.
        public var tokensPerSecond: Double {
            decodeSeconds > 0 ? Double(tokens.count) / decodeSeconds : 0
        }
    }

    /// - Parameter onToken: called per accepted token; return `false` to stop early.
    public func generate(
        inputIds: MLXArray,
        pixelValues: MLXArray? = nil,
        grid: [(t: Int, h: Int, w: Int)] = [],
        maxTokens: Int = 256,
        eosIds: Set<Int> = [],
        onToken: ((Int) throws -> Bool)? = nil
    ) throws -> GenerationResult {
        let cache = newCache()
        let promptTokens = inputIds.dim(1)

        let t0 = Date()
        var logits = try callAsFunction(
            inputIds: inputIds, pixelValues: pixelValues, grid: grid, cache: cache)
        var next = argMax(logits[0..., -1, 0...], axis: -1)
        eval(next)
        let prefill = Date().timeIntervalSince(t0)

        let t1 = Date()
        var tokens: [Int] = []
        for _ in 0 ..< maxTokens {
            let id = Int(next.item(Int32.self))
            if eosIds.contains(id) { break }
            tokens.append(id)
            if let onToken, try !onToken(id) { break }

            logits = step(next.reshaped([1, 1]), cache: cache)
            next = argMax(logits[0..., -1, 0...], axis: -1)
            eval(next)
        }
        let decode = Date().timeIntervalSince(t1)

        return GenerationResult(
            tokens: tokens, promptTokens: promptTokens,
            prefillSeconds: prefill, decodeSeconds: decode)
    }
}
