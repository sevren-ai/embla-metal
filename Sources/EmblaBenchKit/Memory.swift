import Darwin
import EmblaMetal
import Foundation

/// The process's memory as the system counts it: the physical footprint (what iOS's memory limit
/// is held against), its peak since launch, and resident pages (file-backed weights included).
func processMemory() -> (footprint: Int, peak: Int, resident: Int) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    guard kr == KERN_SUCCESS else { return (0, 0, 0) }
    return (Int(info.phys_footprint), Int(info.ledger_phys_footprint_peak), Int(info.resident_size))
}

func mib(_ b: Int) -> String { String(format: "%.0f MiB", Double(b) / 1048576) }

/// Prints the process's memory and the engine's own allocations.
func printMemory(_ what: String, _ engine: Engine) {
    let m = processMemory()
    print("memory \(what): footprint \(mib(m.footprint)) (peak \(mib(m.peak))), resident \(mib(m.resident)), "
          + "Metal allocated \(mib(engine.ctx.device.currentAllocatedSize))")
    for (name, bytes) in engine.memoryBreakdown where bytes > 0 { print(String(format: "  %-38@ %@", name as NSString, mib(bytes))) }
}

/// `embla-bench mem <model dir> [prompt tokens] [new tokens]`: memory after loading, then after a
/// prompt (EMBLA_PROMPT_FILE's first tokens, else a pattern) and greedy decoding, with the peak.
func runMemory(_ args: [String]) throws {
    let p = args.count > 1 ? Int(args[1])! : 4096
    let n = args.count > 2 ? Int(args[2])! : 256
    let before = processMemory()
    print("memory at start: footprint \(mib(before.footprint)), resident \(mib(before.resident))")
    let engine = try Engine(modelDirectory: URL(fileURLWithPath: args[0]), maxContext: max(4096, p + n + 64))
    printMemory("after loading", engine)
    var prompt: [Int] = []
    if let file = ProcessInfo.processInfo.environment["EMBLA_PROMPT_FILE"] {
        prompt = try String(contentsOfFile: file, encoding: .utf8).split(whereSeparator: \.isWhitespace).map { Int($0)! }
    }
    while prompt.count < p { prompt += [758, 6426, 314, 29103, 368, 13, 198, 46447] }
    let r = engine.generate(prompt: Array(prompt.prefix(p)), count: n)
    print(String(format: "prompt %d tokens in %.0f ms, then %d tokens at %.0f tok/s", p, engine.prefillSeconds * 1e3, n, 1 / r.wallPerToken))
    printMemory("after \(p) + \(n) tokens", engine)
}
