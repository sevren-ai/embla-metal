import Foundation
import Testing
@testable import EmblaMetal

/// The released Embla 1 config.json (sevren-ai/Embla1-4bit), without its quantization entries and token ids.
func embla1Config() -> [String: Any] {
    let kinds = (0 ..< 32).map { i in
        i < 16 ? (i == 7 ? "full_attention" : "sliding_attention") : ((i - 16) % 4 == 0 ? "full_attention" : "sparse_attention")
    }
    return [
        "architectures": ["EmblaForCausalLM"], "model_type": "embla", "attn_res_block": 4, "dtype": "bfloat16",
        "engram_conv": 4, "engram_head_dim": 128, "engram_heads": 8, "engram_init_std": 1.0, "engram_layer": 0,
        "engram_orders": [2, 3], "engram_page_bytes": 4096, "engram_page_heads": 4, "engram_pages": 209716,
        "engram_table": "sparse", "final_logit_softcapping": 15.0, "head_dim": 128, "hidden_size": 2048,
        "intermediate_size": 2048, "kv_sources": ["7": 7, "16": 16, "20": 16, "24": 7, "28": 7], "layer_types": kinds,
        "mlp_layer_types": ["dense"] + [String](repeating: "sparse", count: 31), "moe_intermediate_size": 512,
        "num_attention_heads": 16, "num_experts": 96, "num_experts_per_tok": 8, "num_hidden_layers": 32,
        "num_key_value_heads": 2, "num_prefill_layers": 16, "rms_norm_eps": 0.0078125,
        "rope_parameters": ["partial_rotary_factor": 0.5, "rope_theta": 10000.0, "rope_type": "default"],
        "shared_expert_intermediate_size": 1024, "sliding_num_attention_heads": 16, "sliding_num_key_value_heads": 4,
        "sliding_window": 128, "sparse_recent": 128, "sparse_topk": 1024, "tie_word_embeddings": false,
        "use_cache": true, "use_qk_norm": true, "vocab_size": 65536,
        "quantization": ["bits": 4, "group_size": 64, "mode": "affine"],
    ]
}

func parse(_ c: [String: Any]) throws -> ModelConfig {
    try ModelConfig(json: JSONSerialization.data(withJSONObject: c))
}

@Test func embla1DerivesTheEnginesFormerConstants() throws {
    let c = try parse(embla1Config())
    #expect(c.unknownOptions.isEmpty)
    try Engine.check(c)
    #expect(c.bridges == [7: [24, 28], 16: [20]])
    #expect(c.selects == [16, 20, 24, 28])
    #expect(c.blockFull(17) == 16 && c.blockFull(31) == 28)
    #expect((0 ..< 32).map(c.sources) == (0 ..< 32).map { $0 == 0 ? 1 : 2 + $0 / 4 })
    #expect(c.finalSources == 9 && c.sourceSlots == 9)
    #expect(c.mixSlots == 3)
    #expect(Engine.queryColumns(c) == 69)
    #expect(Engine.moeSlices(c) == 80)
    #expect(Engine.neuronMajorBytes(c) == 96 * 512 * 256 * 4 + 2 * 96 * 8 * 2048 * 2 + 1024 * 256 * 4 + 2 * 16 * 2048 * 2)
    #expect(c.moeLayers == Array(1 ..< 32))
}

@Test func anUnknownOptionIsNotIgnored() throws {
    var j = embla1Config()
    j["some_new_option"] = 3
    let c = try parse(j)
    #expect(c.unknownOptions == ["some_new_option"])
    #expect(throws: EngineError.self) { try Engine.check(c) }
}

@Test func anUnknownLayerKindIsRefused() throws {
    var j = embla1Config()
    j["mlp_layer_types"] = ["dense", "some_new_kind"] + [String](repeating: "sparse", count: 30)
    #expect(throws: EngineError.self) { try parse(j) }
    j = embla1Config()
    j["layer_types"] = ["some_new_kind"] + [String](repeating: "sliding_attention", count: 31)
    #expect(throws: EngineError.self) { try parse(j) }
}

@Test func aShapeTheKernelsDoNotTakeIsRefused() throws {
    var j = embla1Config()
    j["hidden_size"] = 4096
    #expect(throws: EngineError.self) { try Engine.check(parse(j)) }
    j = embla1Config()
    j.removeValue(forKey: "kv_sources")
    #expect(throws: EngineError.self) { try parse(j) }
}

/// Embla 1.1's config (Embla 1 with an encoder loop, router mixes, L16's own K/V mix and MLP-less layers).
func embla11Config() -> [String: Any] {
    var j = embla1Config()
    j["kv_sources"] = ["7": 7, "16": 16, "20": 16, "24": 16, "28": 16]
    j["kv_mix_layers"] = [16]
    j["router_mix_layers"] = [2, 3, 4, 5] + Array(8 ..< 16)
    j["loop_config"] = ["start": 8, "end": 16, "num_passes": 2, "mlp_skip_layers": [[Int](), [14, 15]]] as [String: Any]
    var mlp = ["dense"] + [String](repeating: "sparse", count: 31)
    for i in [1, 6, 7] { mlp[i] = "none" }
    j["mlp_layer_types"] = mlp
    return j
}

@Test func embla11DerivesItsLayout() throws {
    let c = try parse(embla11Config())
    #expect(c.unknownOptions.isEmpty)
    try Engine.check(c)
    #expect(c.loop == 8 ..< 16 && c.loopBlocks == 2 && c.loopSlot == 4)
    #expect(c.bridges == [16: [20, 24, 28]])
    #expect(c.attentionMixes(16) == 5 && c.attentionMixes(7) == 1)
    #expect((0 ..< 32).filter(c.hasRouterMix) == [2, 3, 4, 5] + Array(8 ..< 16))
    #expect(c.mixSlots == 5)
    // sources: the first pass as Embla 1's up to the loop's end, then the two b* after it
    #expect(c.sources(15) == 5 && c.sources(16) == 8 && c.finalSources == 11 && c.sourceSlots == 11)
    #expect(c.loopSources(8) == 6 && c.loopSources(12) == 7)
    #expect(c.moeLayers == [2, 3, 4, 5] + Array(8 ..< 32))
    #expect(!c.loopHasMLP(14) && c.loopHasMLP(13) && !c.hasMLP(1))
    // the passes: 0 ..< 16, the loop's 8 ..< 16 again, then 16 ..< 32
    let p = Engine.passes(c)
    #expect(p.count == 40 && p[16] == Engine.Pass(i: 8, pass: 1) && p[24] == Engine.Pass(i: 16, pass: 0))
    // columns: 77 first-pass queries, engram and final, then 20 for the loop
    #expect(Engine.queryColumns(c) == 99)
}

@Test func aLoopTheEngineDoesNotRunIsRefused() throws {
    var j = embla11Config()
    j["loop_config"] = ["start": 16, "end": 24, "num_passes": 2]   // past the prefill half, and full layers in it
    #expect(throws: EngineError.self) { try Engine.check(parse(j)) }
    j = embla11Config()
    j["loop_config"] = ["start": 8, "end": 16, "num_passes": 2, "pass_form": "shared"]
    #expect(try parse(j).unknownOptions == ["loop_config.pass_form"])
    j["loop_config"] = ["start": 8, "end": 16, "num_passes": 3]
    #expect(try parse(j).unknownOptions == ["loop_config.num_passes"])
    j["loop_config"] = ["start": 8, "end": 16, "num_passes": 2, "mlp_skip_layers": [[14], [15]]]
    #expect(try parse(j).unknownOptions == ["loop_config.mlp_skip_layers"])
    j = embla11Config()
    j["router_mix_layers"] = [1]   // layer 1 has no MLP
    #expect(throws: EngineError.self) { try Engine.check(parse(j)) }
}
