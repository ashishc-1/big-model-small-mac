import Foundation
import Observation

/// Starts and stops the model server (the `llm` launcher) and streams answers from it.
@MainActor @Observable final class Engine {
    enum State: Equatable { case asleep, loading, ready, failed(String) }

    struct Model: Identifiable, Hashable { let id, name, detail, file: String }
    static let models = [
        Model(id: "mistral", name: "Mistral 5 Nano", detail: "Best answers", file: "mistral5-nano-iq2s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf"),
        Model(id: "small", name: "Mistral 5 Nano, small", detail: "Lighter build", file: "mistral5-nano-iq2xxs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf"),
        Model(id: "flash", name: "Qwen3.8 Flash-Next", detail: "Knows more facts, makes more up", file: "flash-next-fast/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"),
    ]

    private(set) var state = State.asleep
    private(set) var memoryGB = 0.0
    private(set) var installed = !Engine.available.isEmpty
    var generating = false { didSet { touch() } }

    @ObservationIgnored private var process: Process?
    @ObservationIgnored private var lifeline: Pipe?
    @ObservationIgnored private var port = 0
    @ObservationIgnored private var key = ""
    @ObservationIgnored private var idleWired = 0.0
    @ObservationIgnored private var lastUse = Date()
    @ObservationIgnored private var timer: Timer?
    @ObservationIgnored private var pressure: DispatchSourceMemoryPressure?
    @ObservationIgnored private var loading: Task<Bool, Never>?

    static let log = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/LocalLLM.log")

    /// The downloaded app has the engine inside. The one that build.sh makes uses the project folder.
    static let packaged: URL? = {
        guard let r = Bundle.main.resourceURL, let f = Bundle.main.privateFrameworksURL,
              FileManager.default.fileExists(atPath: r.appendingPathComponent("llm").path), FileManager.default.isExecutableFile(atPath: f.appendingPathComponent("llama-server").path) else { return nil }
        return r
    }()
    /// The folder with the launcher.
    static var root: URL? {
        if let packaged { return packaged }
        let d = UserDefaults.standard
        for p in [d.string(forKey: "root"), Bundle.main.object(forInfoDictionaryKey: "LLMRoot") as? String].compactMap({ $0 })
        where FileManager.default.isExecutableFile(atPath: p + "/llm") { return URL(fileURLWithPath: p) }
        return nil
    }
    static var available: [Model] {
        guard let d = modelsFolder else { return [] }
        return models.filter { file($0, in: d) != nil }
    }
    /// A model's file: in its own folder, or directly in the chosen one, as when somebody already had it.
    static func file(_ m: Model, in d: URL) -> URL? {
        [m.file, (m.file as NSString).lastPathComponent].map { d.appendingPathComponent($0) }.first { FileManager.default.fileExists(atPath: $0.path) }
    }
    static var modelsFolder: URL? {
        guard packaged != nil else { return root?.appendingPathComponent("models") }
        if let p = UserDefaults.standard.string(forKey: "models"), !p.isEmpty { return URL(fileURLWithPath: p) }
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("LocalLLM/models")
    }
    /// What the downloaded app fetches. The address names one fixed version of the file.
    static var download: Downloader.Item {
        let f = models[0].file, name = (f as NSString).lastPathComponent
        return .init(url: URL(string: "https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/e91443894077fb5c48c426c242fe05e277bf9137/\(name)")!,
                     bytes: 34_051_706_464, sha256: "b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d", to: (modelsFolder ?? URL(fileURLWithPath: "/")).appendingPathComponent(f))
    }
    func refresh() { installed = !Self.available.isEmpty }
    /// Uses a model that is already on this Mac. Takes the folder or the file, and says what is wrong if that does not work.
    func use(_ picked: URL) -> String? {
        let d = picked.pathExtension.lowercased() == "gguf" ? picked.deletingLastPathComponent() : picked, name = (Self.models[0].file as NSString).lastPathComponent
        for c in [d, d.appendingPathComponent("models")] {
            guard Self.models.contains(where: { Self.file($0, in: c) != nil }) else { continue }
            if let f = Self.file(Self.models[0], in: c) { let n = Downloader.size(f); guard n == Self.download.bytes else { return "That file is not complete: it has \(Downloader.gb(n)) of \(Downloader.gb(Self.download.bytes))." } }
            sleep(); UserDefaults.standard.set(c.path, forKey: "models"); refresh(); return nil
        }
        return "The model is not in “\(d.lastPathComponent)”. Choose the folder with the file \(name)."
    }
    /// The app deletes only what it has downloaded itself.
    static var ownsModel: Bool {
        let d = UserDefaults.standard
        guard let p = d.string(forKey: "models"), !p.isEmpty else { return true }
        return d.string(forKey: "downloadedTo") == p || available.isEmpty
    }
    func downloaded() { UserDefaults.standard.set(Self.modelsFolder?.path, forKey: "downloadedTo"); refresh() }
    /// Goes back to the app's own folder. The file stays where it is.
    func forgetFolder() { sleep(); UserDefaults.standard.removeObject(forKey: "models"); refresh() }
    /// Deletes the downloaded model, also an unfinished one.
    func deleteModel() {
        guard Self.ownsModel else { return }
        sleep(); let i = Self.download
        for u in [i.to, i.part] { try? FileManager.default.removeItem(at: u) }
        refresh()
    }
    var model: Model {
        let id = UserDefaults.standard.string(forKey: "model") ?? "mistral"
        return Self.available.first { $0.id == id } ?? Self.available.first ?? Self.models[0]
    }

    init() {
        let t = Timer(timeInterval: 3, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.tick() } }
        t.tolerance = 1; RunLoop.main.add(t, forMode: .common); timer = t
        // when the whole Mac runs out of memory, give the model's part back, unless it is writing
        let s = DispatchSource.makeMemoryPressureSource(eventMask: .critical, queue: .main)
        s.setEventHandler { [weak self] in MainActor.assumeIsolated { guard let self, !self.generating, self.state == .ready else { return }; self.sleep() } }
        s.resume(); pressure = s
    }

    func touch() { lastUse = Date() }

    /// What the system pins without the model: the lowest value seen while it was off, as another program may be using a lot right now.
    @discardableResult private func noteIdle() -> Double {
        let d = UserDefaults.standard, now = Self.wiredGB(), old = d.double(forKey: "idleWired")
        if old == 0 || now < old - 0.05 { d.set(now, forKey: "idleWired"); return now }
        return old
    }

    private func tick() {
        guard process != nil else { noteIdle(); return }
        // macOS lets go of the GPU's memory between answers, so show the most it has taken since the start
        let m = Self.wiredGB() - idleWired
        if m > memoryGB + 0.05 { memoryGB = m }
        let minutes = UserDefaults.standard.object(forKey: "sleepAfter") as? Int ?? 0
        if state == .ready, !generating, minutes > 0, Date().timeIntervalSince(lastUse) > Double(minutes * 60) { sleep() }
    }

    /// Loads the model if needed. True when it is ready.
    func wake() async -> Bool {
        if state == .ready { touch(); return true }
        if let l = loading { return await l.value }
        let t = Task { await load() }; loading = t
        let ok = await t.value; loading = nil
        return ok
    }

    private func load() async -> Bool {
        guard let root = Self.root else { state = .failed("The folder with the model was not found. Choose it in Settings."); return false }
        refresh(); guard installed else { state = Self.packaged == nil ? .failed("No model file was found in \(root.lastPathComponent)/models.") : .asleep; return false }
        stopProcess()
        state = .loading; idleWired = noteIdle(); port = Self.freePort(); key = UUID().uuidString
        let d = UserDefaults.standard, p = Process(), pipe = Pipe()
        p.executableURL = URL(fileURLWithPath: "/bin/bash")
        // the server ends with this app, also after a crash: `cat` returns when the pipe closes
        p.arguments = ["-c", #"exec 3<&0; /bin/bash ./llm "$0" </dev/null & S=$!; (cat <&3 >/dev/null; kill $S 2>/dev/null) & W=$!; trap 'kill $S $W 2>/dev/null' TERM INT; wait $S; R=$?; kill $W 2>/dev/null; pkill -P $W 2>/dev/null; exit $R"#, model.id]
        p.currentDirectoryURL = root
        var env = ProcessInfo.processInfo.environment
        env["NO_OPEN"] = "1"; env["PORT"] = String(port); env["LLAMA_API_KEY"] = key
        if Self.packaged != nil, let m = Self.modelsFolder { env["LLM_MODELS"] = m.path; env["LLM_ENGINE"] = Bundle.main.privateFrameworksURL?.path }
        if model.id != "flash", d.bool(forKey: "fast") { env["BIAS"] = "1.6" }
        if model.id != "flash" { env["CACHE"] = String(d.object(forKey: "cache") as? Int ?? 1850) }
        p.environment = env
        FileManager.default.createFile(atPath: Self.log.path, contents: nil)
        let out = try? FileHandle(forWritingTo: Self.log)
        p.standardOutput = out; p.standardError = out; p.standardInput = pipe
        p.terminationHandler = { [weak self] q in Task { @MainActor in self?.ended(q) } }
        do { try p.run() } catch { state = .failed("The model could not be started: \(error.localizedDescription)"); return false }
        process = p; lifeline = pipe
        for _ in 0..<400 {
            try? await Task.sleep(for: .milliseconds(300))
            guard process === p, p.isRunning else { return false }
            if await healthy() {
                await warmUp()
                guard process === p else { return false }
                state = .ready; touch(); tick(); return true
            }
        }
        stopProcess(); state = .failed("The model did not start within two minutes."); return false
    }

    private func ended(_ p: Process) {
        guard process === p else { return }
        process = nil; lifeline = nil; memoryGB = 0
        state = .failed("The model stopped unexpectedly. Details are in Library/Logs/LocalLLM.log.")
    }

    func sleep() { stopProcess(); state = .asleep }

    func stopProcess() {
        guard let p = process else { return }
        process = nil; memoryGB = 0
        try? lifeline?.fileHandleForWriting.close(); lifeline = nil
        if p.isRunning { p.terminate() }
    }

    private func request(_ path: String, _ body: [String: Any]? = nil) -> URLRequest {
        var r = URLRequest(url: URL(string: "http://127.0.0.1:\(port)\(path)")!, timeoutInterval: 600)
        r.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        if let body { r.httpMethod = "POST"; r.setValue("application/json", forHTTPHeaderField: "Content-Type"); r.httpBody = try? JSONSerialization.data(withJSONObject: body) }
        return r
    }
    private func healthy() async -> Bool {
        guard let (_, a) = try? await URLSession.shared.data(for: request("/health")) else { return false }
        return (a as? HTTPURLResponse)?.statusCode == 200
    }
    /// One word of output pages the weights in, so that the first real answer starts quickly.
    private func warmUp() async {
        _ = try? await URLSession.shared.data(for: request("/v1/chat/completions", ["messages": [["role": "user", "content": "Hi"]], "max_tokens": 1]))
    }

    enum Piece { case thinking(String), text(String), done(tokens: Int, speed: Double, context: Int, full: Bool) }

    func answer(_ messages: [[String: String]], effort: String) -> AsyncThrowingStream<Piece, Error> {
        var body: [String: Any] = ["messages": messages, "stream": true, "stream_options": ["include_usage": true]]
        body["chat_template_kwargs"] = model.id == "flash" ? ["enable_thinking": effort != "low"] : ["reasoning_effort": effort]
        let req = request("/v1/chat/completions", body)
        return AsyncThrowingStream { c in
            let t = Task.detached {
                do {
                    let (bytes, resp) = try await URLSession.shared.bytes(for: req)
                    guard (resp as? HTTPURLResponse)?.statusCode == 200 else {
                        var s = ""; for try await l in bytes.lines { s += l; if s.count > 2000 { break } }
                        let j = (try? JSONSerialization.jsonObject(with: Data(s.utf8))) as? [String: Any]
                        throw Failure(((j?["error"] as? [String: Any])?["message"] as? String) ?? "The model refused the request.")
                    }
                    var full = false, tokens = 0, speed = 0.0, context = 0
                    for try await line in bytes.lines {
                        guard line.hasPrefix("data: ") else { continue }
                        let d = line.dropFirst(6); if d == "[DONE]" { break }
                        guard let j = (try? JSONSerialization.jsonObject(with: Data(d.utf8))) as? [String: Any] else { continue }
                        if let ch = (j["choices"] as? [[String: Any]])?.first {
                            if let x = ch["delta"] as? [String: Any] {
                                if let s = x["reasoning_content"] as? String, !s.isEmpty { c.yield(.thinking(s)) }
                                if let s = x["content"] as? String, !s.isEmpty { c.yield(.text(s)) }
                            }
                            if ch["finish_reason"] as? String == "length" { full = true }
                        }
                        if let u = j["usage"] as? [String: Any] { context = u["total_tokens"] as? Int ?? context }
                        if let m = j["timings"] as? [String: Any] { tokens = m["predicted_n"] as? Int ?? 0; speed = m["predicted_per_second"] as? Double ?? 0 }
                    }
                    c.yield(.done(tokens: tokens, speed: speed, context: context, full: full)); c.finish()
                } catch { c.finish(throwing: error) }
            }
            c.onTermination = { _ in t.cancel() }
        }
    }
    struct Failure: LocalizedError { let text: String; init(_ t: String) { text = t }; var errorDescription: String? { text } }

    /// Memory the whole system has pinned. The model's share is the rise since it started, which its own process does not show.
    static func wiredGB() -> Double {
        var s = vm_statistics64(), n = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.stride / MemoryLayout<integer_t>.stride)
        let r = withUnsafeMutablePointer(to: &s) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &n) } }
        return r == KERN_SUCCESS ? Double(s.wire_count) * Double(getpagesize()) / 1e9 : 0
    }
    static func freePort() -> Int {
        let f = socket(AF_INET, SOCK_STREAM, 0); defer { close(f) }
        var a = sockaddr_in(); a.sin_family = sa_family_t(AF_INET); a.sin_addr.s_addr = inet_addr("127.0.0.1"); var l = socklen_t(MemoryLayout<sockaddr_in>.size)
        let ok = withUnsafeMutablePointer(to: &a) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(f, $0, l) == 0 && getsockname(f, $0, &l) == 0 } }
        return ok ? Int(UInt16(bigEndian: a.sin_port)) : 28080
    }
}
