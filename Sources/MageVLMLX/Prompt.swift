import Foundation
import Tokenizers

/// Prompt construction for Mage-VL — a Swift transcription of the hub's `chat_template.jinja`
/// plus `processing_mage_vl.MageVLProcessor`'s image-pad expansion.
///
/// The template is rendered here rather than through a Jinja engine because the shape is small,
/// fixed, and worth being able to read: ChatML with a default system turn, and a vision block
/// that the processor then expands. Getting the expansion wrong shifts every subsequent
/// position, and the failure is a fluent, confidently wrong answer rather than an error — which
/// is why `MageVL.inputEmbeddings` also throws on a slot-count mismatch.
public struct MageVLPrompt: Sendable {
    public static let imStart = "<|im_start|>"
    public static let imEnd = "<|im_end|>"
    public static let visionStart = "<|vision_start|>"
    public static let visionEnd = "<|vision_end|>"
    public static let imagePad = "<|image_pad|>"
    public static let videoPad = "<|video_pad|>"

    public static let defaultSystem = "You are a helpful assistant."

    /// Merged-token count for one grid: `t·h·w / merge²`, matching
    /// `processing_mage_vl.py`'s `image_token_counts`.
    public static func tokenCount(for grid: (t: Int, h: Int, w: Int), spatialMergeSize: Int) -> Int {
        (grid.t * grid.h * grid.w) / (spatialMergeSize * spatialMergeSize)
    }

    /// Render the chat prompt. `imageGrids` supplies one grid per image, in order; each expands
    /// to its own run of `<|image_pad|>`.
    ///
    /// Mirrors the template exactly, newlines included — the template emits a `\n` after every
    /// role marker and after `<|im_end|>`.
    public static func render(
        question: String,
        imageGrids: [(t: Int, h: Int, w: Int)] = [],
        spatialMergeSize: Int = 2,
        system: String = defaultSystem,
        addGenerationPrompt: Bool = true
    ) -> String {
        var s = "\(imStart)system\n\(system)\(imEnd)\n"
        s += "\(imStart)user\n"
        for grid in imageGrids {
            let n = tokenCount(for: grid, spatialMergeSize: spatialMergeSize)
            s += visionStart + String(repeating: imagePad, count: n) + visionEnd
        }
        s += question + imEnd + "\n"
        if addGenerationPrompt {
            s += "\(imStart)assistant\n"
        }
        return s
    }
}

/// Loads the hub tokenizer and encodes prompts.
public struct MageVLTokenizer: Sendable {
    public let tokenizer: any Tokenizer
    public let eosIds: Set<Int>

    public init(directory: URL) async throws {
        // `<|im_end|>` is the turn terminator the template emits; generation_config also lists
        // it alongside <|endoftext|>. Stopping on either keeps a turn from running to maxTokens.
        let tok = try await AutoTokenizer.from(modelFolder: directory)
        tokenizer = tok
        var ids = Set<Int>()
        for marker in [MageVLPrompt.imEnd, "<|endoftext|>"] {
            let encoded = tok.encode(text: marker)
            if encoded.count == 1 { ids.insert(encoded[0]) }
        }
        eosIds = ids
    }

    public func encode(_ text: String) -> [Int] {
        tokenizer.encode(text: text)
    }

    public func decode(_ ids: [Int]) -> String {
        tokenizer.decode(tokens: ids)
    }
}
