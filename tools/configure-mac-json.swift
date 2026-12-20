import Foundation

struct ModelConfig: Codable {
    var backend: String
    var role: String
    var device: String
    var paths: [String: String]
    var library: String?
    var contextTokens: Int?
    var maxTokens: Int?
    var threads: Int?
    var streaming: Bool?
}

struct MacConfig: Codable {
    var library: String
    var harnessEnvFile: String?
    var hardwareSocket: String?
    var routerTimeout: Double?
    var outputTimeout: Double?
    var sttTimeout: Double?
    var ttsTimeout: Double?
    var routeConfidenceThreshold: Double?
    var sttConfidenceThreshold: Double?
    var routerContextEnabled: Bool?
    var directLLM: Bool?
    var shortOutput: Bool?
    var performanceDirectory: String?
    var startupReminder: Bool?
    var startupReminderText: String?
    var models: [String: ModelConfig]
}


// MARK: - Configure Models/native.local.json

let args = CommandLine.arguments
var outPath = "Models/native.local.json"
if let idx = args.firstIndex(of: "--output"), idx + 1 < args.count {
    outPath = args[idx + 1]
}
let sourcePath = FileManager.default.fileExists(atPath: "Models/native.local.json")
    ? "Models/native.local.json"
    : "Models/native.example.json"
let files = FileManager.default

guard files.fileExists(atPath: sourcePath),
      let data = files.contents(atPath: sourcePath) else {
    fputs("[configure-mac-json.swift] Failed to read \(sourcePath)\n", stderr)
    exit(1)
}

var cfg = try JSONDecoder().decode(MacConfig.self, from: data)
cfg.library = "../.build/native/libdeskpet_inference.dylib"
cfg.harnessEnvFile = "../../deskpet-harness/.env"

if var router = cfg.models["router"] {
    router.backend = "llama.cpp"
    router.device = "metal"
    router.library = nil
    router.paths = [
        "model": "router/backbone-merged-q4_0.gguf",
        "heads": "router/heads-f16.gguf",
        "config": "router/router_config.json",
        "chat_template": "router/tokenizer/chat_template.jinja",
    ]
    if router.contextTokens == nil || router.contextTokens == 0 { router.contextTokens = 2560 }
    if router.maxTokens == nil || router.maxTokens == 0 { router.maxTokens = 128 }
    if router.threads == nil || router.threads == 0 { router.threads = 2 }
    cfg.models["router"] = router
}

if var output = cfg.models["output"] {
    output.backend = "llama.cpp"
    output.device = "metal"
    output.library = nil
    output.paths = [
        "model": "output/qwen-2b-q4_0.gguf",
    ]
    if output.contextTokens == nil || output.contextTokens == 0 { output.contextTokens = 2048 }
    if output.maxTokens == nil || output.maxTokens == 0 { output.maxTokens = 128 }
    if output.threads == nil || output.threads == 0 { output.threads = 2 }
    cfg.models["output"] = output
}

if var vad = cfg.models["vad"] {
    vad.backend = "sherpa-onnx"
    vad.device = "metal"
    vad.library = nil
    vad.paths = ["model": "vad/silero_vad.onnx"]
    cfg.models["vad"] = vad
}

if var emotion = cfg.models["emotion"] {
    emotion.backend = "onnxruntime"
    emotion.device = "metal"
    emotion.library = nil
    emotion.paths = [
        "model": "emotion/model.onnx",
        "tokenizer": "emotion/tokenizer.json",
    ]
    cfg.models["emotion"] = emotion
}

func firstExistingRelative(in subdirs: [String], candidates: [String]) -> String? {
    for dir in subdirs {
        for name in candidates {
            let rel = dir + "/" + name
            if files.fileExists(atPath: "Models/" + rel) {
                return rel
            }
        }
    }
    return nil
}

func firstMatchingFile(in dir: String, prefix: String, suffixes: [String]) -> String? {
    guard let entries = try? files.contentsOfDirectory(atPath: "Models/" + dir) else { return nil }
    for suffix in suffixes {
        if let hit = entries.sorted().first(where: { $0.hasPrefix(prefix) && $0.hasSuffix(suffix) }) {
            return dir + "/" + hit
        }
    }
    return nil
}

func matchingDirs(under parent: String, prefix: String) -> [String] {
    guard let entries = try? files.contentsOfDirectory(atPath: "Models/" + parent) else { return [] }
    return entries.filter { $0.lowercased().hasPrefix(prefix) }.sorted().map { parent + "/" + $0 }
}

// MARK: - STT: Korean streaming Zipformer 174M INT8 (sherpa-onnx)
if var stt = cfg.models["stt"] {
    stt.backend = "sherpa-onnx"
    stt.device = "metal"
    stt.library = nil
    stt.contextTokens = 0
    stt.maxTokens = 0
    if (stt.threads ?? 0) <= 0 { stt.threads = 4 }

    let sttDirs = matchingDirs(under: "stt", prefix: "icefall-asr-ko-streaming-zipformer")
        + matchingDirs(under: "stt", prefix: "sherpa-onnx-streaming-zipformer-korean")
        + ["stt/icefall-asr-ko-streaming-zipformer-174m"]
    let baseDir = sttDirs.first(where: { files.fileExists(atPath: "Models/" + $0 + "/tokens.txt") })
        ?? "stt/icefall-asr-ko-streaming-zipformer-174m"
    let enc = firstMatchingFile(in: baseDir, prefix: "encoder", suffixes: ["chunk-64-left-128.int8.onnx", ".int8.onnx", ".onnx"])
        ?? "\(baseDir)/encoder-epoch-99-avg-1-chunk-64-left-128.int8.onnx"
    let dec = firstMatchingFile(in: baseDir, prefix: "decoder", suffixes: ["chunk-64-left-128.int8.onnx", ".int8.onnx", ".onnx"])
        ?? "\(baseDir)/decoder-epoch-99-avg-1-chunk-64-left-128.int8.onnx"
    let joi = firstMatchingFile(in: baseDir, prefix: "joiner", suffixes: ["chunk-64-left-128.int8.onnx", ".int8.onnx", ".onnx"])
        ?? "\(baseDir)/joiner-epoch-99-avg-1-chunk-64-left-128.int8.onnx"
    stt.streaming = true
    stt.paths = [
        "encoder": enc,
        "decoder": dec,
        "joiner": joi,
        "tokens": baseDir + "/tokens.txt",
    ]
    cfg.models["stt"] = stt
}

// MARK: - TTS: MeloTTS Korean (ONNX Runtime, Mac CPU)
if var tts = cfg.models["tts"] {
    tts.backend = "onnxruntime"
    tts.device = "cpu"
    tts.library = nil

    let meloDirs = matchingDirs(under: "tts", prefix: "melotts")
        + ["tts/melotts-kr-onnx"]
    let baseDir = meloDirs.first(where: { files.fileExists(atPath: "Models/" + $0 + "/symbols.json") })
        ?? "tts/melotts-kr-onnx"
    let modelRel = firstExistingRelative(in: [baseDir], candidates: ["melotts_kr_int8.onnx", "melotts_kr_fp16.onnx", "melotts_kr_fp32.onnx", "model.int8.onnx", "model.onnx"])
        ?? "\(baseDir)/melotts_kr_int8.onnx"
    var paths: [String: String] = [
        "model": modelRel,
        "symbols": baseDir + "/symbols.json",
        "config": baseDir + "/melotts_kr_config.json",
    ]
    if let bertRel = firstExistingRelative(in: [baseDir], candidates: ["bert_kor.int8.onnx", "bert.int8.onnx", "bert_kor.onnx", "bert.onnx"]),
       let bertTokRel = firstExistingRelative(in: [baseDir], candidates: ["bert_tokenizer.json", "tokenizer.json"]) {
        paths["bert"] = bertRel
        paths["bert_tokenizer"] = bertTokRel
    }
    tts.contextTokens = 0
    tts.maxTokens = 0
    if (tts.threads ?? 0) <= 0 || tts.threads == 2 { tts.threads = 4 }
    tts.paths = paths
    cfg.models["tts"] = tts
}

let encoder = JSONEncoder()
encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
var outData = try encoder.encode(cfg)
outData.append(0x0A)
try outData.write(to: URL(fileURLWithPath: outPath))
