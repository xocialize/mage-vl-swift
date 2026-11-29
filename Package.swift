// swift-tools-version: 6.2
import PackageDescription

// mage-vl-swift — microsoft/Mage-VL (Apache-2.0) for MLXEngine. ONE repo, TWO products:
//   • MageVLMLX — engine-agnostic Swift/MLX core (no MLXToolKit dep; usable standalone)
//   • MLXMageVL — the ModelPackage serving BOTH `imageAnalysis` and `videoAnalysis`
//
// Two surfaces, one package: Mage-VL is a single model, so licence / requirements / footprint are
// declared once on one manifest and `run(_:)` dispatches on `request.capability`.
// `videoAnalysis` already exists in the contract (Capability.swift) and has no provider — this is
// the first, so no core change is needed.
//
// PATH B FOR BOTH HALVES. Unlike the Python port — where `mlx_vlm.models.qwen3.LanguageModel`
// takes `inputs_embeds` and the decoder was pure reuse — nothing in mlx-swift-lm is reachable:
// `Qwen3Attention` / `Qwen3MLP` / `Qwen3TransformerBlock` are all INTERNAL, and
// `Qwen3ModelInner.layers` is `fileprivate` with a `callAsFunction` that embeds tokens itself.
// So the decoder is translated here too. Verified against the 3.31.x source, not assumed.
let package = Package(
    name: "mage-vl-swift",
    platforms: [
        .macOS(.v26)
    ],
    products: [
        .library(name: "MageVLMLX", targets: ["MageVLMLX"]),
        .library(name: "MLXMageVL", targets: ["MLXMageVL"]),
        .executable(name: "magevl-gate", targets: ["MageVLGate"]),
    ],
    dependencies: [
        // 0.36.0 = the C14 inference-mode gate; supersets 0.27.0's CAN gate and 0.32.0's
        // engine-executed materialisation (contract 1.24.0 — no package-local WeightMaterializer).
        // ≥0.82.1: `ResolvedLane` (contract 1.57.0, engine 0.72.0) is what the lane-label test
        // reads (AB-A-0219), and from 0.74.1 the engine takes mlx-swift from the fleet's fork, so
        // the floor is the fleet's 0.33.1 wave (AB-D-0264) rather than the first engine that
        // would compile.
        .package(url: "https://github.com/xocialize/mlx-engine-swift", from: "0.82.1"),
        // mlx-swift from the fleet's fork: 0.33.1 = upstream 0.33.0 with the vendored MLX's M5
        // head-dim-split attention routes disabled (AB-R-1009, AB-D-0264). This line is the ROOT
        // declaration when the package builds on its own, so it has to name the fork the engine
        // names; same package identity as ml-explore's.
        .package(url: "https://github.com/xocialize/mlx-swift", from: "0.33.1"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.1.6"),
        // KVCache / createAttentionMask / THW come from MLXLMCommon — the same pin
        // qwen3vl-mlx-swift uses. Deliberately NOT MLXLLM or MLXVLM: linking either pulls
        // ModelFactoryRegistry into the host process, where any shared architecture key gets
        // shadowed (the VLM factory is probed first). MLXLMCommon carries no registry.
        // 3.33.0 is the first release on mlx-swift 0.33.
        .package(url: "https://github.com/ml-explore/mlx-swift-lm.git", from: "3.33.0"),
    ],
    targets: [
        .target(
            name: "MageVLMLX",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .target(
            name: "MLXMageVL",
            dependencies: [
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                "MageVLMLX",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "Hub", package: "swift-transformers"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        // Live gates live in the CLI lane, NOT XCTest: the SPM test product's metallib is
        // unreliable for GPU work, and a quantized forward under a CPU pin silently grinds.
        .executableTarget(
            name: "MageVLGate",
            dependencies: [
                "MageVLMLX",
                "MLXMageVL",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "MageVLMLXTests",
            dependencies: [
                "MageVLMLX",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "MLXMageVLTests",
            dependencies: [
                "MLXMageVL",
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "MLXServeCore", package: "mlx-engine-swift"),
                .product(name: "MLXServeConformance", package: "mlx-engine-swift"),
                .product(name: "MLXServeConformanceNN", package: "mlx-engine-swift"),
                "MageVLMLX",
            ]
        ),
    ]
)
