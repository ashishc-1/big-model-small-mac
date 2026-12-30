import Foundation
import Observation

struct Message: Codable, Identifiable, Equatable {
    var id = UUID()
    var fromUser: Bool
    var text = ""
    var files: [Attachment]? = nil
    var thinking = ""
    var thinkingSeconds: Double? = nil
    var tokens: Int? = nil
    var speed: Double? = nil
    var note: String? = nil     // why an answer ended early
    struct Attachment: Codable, Equatable { var name: String; var text: String }

    /// What the model reads: attached files first, then the message.
    var forModel: String {
        guard let files, !files.isEmpty else { return text }
        return files.map { "File \($0.name):\n```\n\($0.text)\n```" }.joined(separator: "\n\n") + "\n\n" + text
    }
}

struct Chat: Codable, Identifiable, Equatable {
    var id = UUID()
    var title = "New chat"
    var updated = Date()
    var messages: [Message] = []
    var context: Int? = nil     // tokens in use after the last answer
}

/// Chats are plain JSON files in Application Support, one per chat. Nothing leaves the Mac.
@MainActor @Observable final class Store {
    private(set) var chats: [Chat] = []
    var selected: UUID?
    @ObservationIgnored let folder: URL
    @ObservationIgnored private var task: Task<Void, Never>?
    private(set) var writingIn: UUID?

    init() {
        folder = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("LocalLLM/chats")
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let f = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        chats = f.filter { $0.pathExtension == "json" }.compactMap { try? JSONDecoder().decode(Chat.self, from: Data(contentsOf: $0)) }.sorted { $0.updated > $1.updated }
    }

    var current: Chat? { chats.first { $0.id == selected } }
    func newChat() { selected = nil }

    private func save(_ c: Chat) { try? JSONEncoder().encode(c).write(to: folder.appendingPathComponent(c.id.uuidString + ".json"), options: .atomic) }
    private func edit(_ id: UUID, save s: Bool = true, _ f: (inout Chat) -> Void) {
        guard let i = chats.firstIndex(where: { $0.id == id }) else { return }
        f(&chats[i]); if s { save(chats[i]) }
    }
    func rename(_ id: UUID, _ t: String) { let t = t.trimmingCharacters(in: .whitespacesAndNewlines); if !t.isEmpty { edit(id) { $0.title = t } } }
    func delete(_ id: UUID) {
        if writingIn == id { stop() }
        // to the Trash, so that a slip can be undone
        try? FileManager.default.trashItem(at: folder.appendingPathComponent(id.uuidString + ".json"), resultingItemURL: nil)
        chats.removeAll { $0.id == id }; if selected == id { selected = nil }
    }

    func send(_ text: String, files: [Message.Attachment], engine: Engine) {
        guard writingIn == nil else { return }
        var c = current ?? Chat()
        if c.messages.isEmpty {
            let t = (text.isEmpty ? files.first?.name ?? "" : text).split(whereSeparator: \.isNewline).first.map(String.init) ?? "New chat"
            c.title = t.count > 48 ? String(t.prefix(46)).trimmingCharacters(in: .whitespaces) + "…" : t
        }
        c.messages.append(Message(fromUser: true, text: text, files: files.isEmpty ? nil : files))
        begin(c, engine)
    }
    /// Answers the last question of the chat again.
    func again(engine: Engine) {
        guard writingIn == nil, var c = current else { return }
        while let l = c.messages.last, !l.fromUser { c.messages.removeLast() }
        if !c.messages.isEmpty { begin(c, engine) }
    }
    func stop() { task?.cancel() }

    private func begin(_ chat: Chat, _ engine: Engine) {
        var c = chat; let history = c.messages, id = c.id
        c.messages.append(Message(fromUser: false)); c.updated = Date()
        chats.removeAll { $0.id == id }; chats.insert(c, at: 0); selected = id; save(c)
        writingIn = id
        task = Task { await write(id, history, engine); writingIn = nil; engine.generating = false }
    }

    private func write(_ id: UUID, _ history: [Message], _ engine: Engine) async {
        func last(save s: Bool = false, _ f: (inout Message) -> Void) { edit(id, save: s) { c in if let i = c.messages.indices.last { f(&c.messages[i]) } } }
        guard await engine.wake() else {
            if case .failed(let why) = engine.state { last(save: true) { $0.note = why } } else { last(save: true) { $0.note = "Stopped." } }
            return
        }
        if Task.isCancelled { last(save: true) { $0.note = "Stopped." }; return }
        engine.generating = true
        let d = UserDefaults.standard, (msgs, dropped) = Self.fit(history, instructions: d.string(forKey: "instructions") ?? "")
        var think = "", text = "", shown = Date.distantPast, start = Date(), thought: Double?
        func show(_ force: Bool = false) { // at most about 12 times per second: drawing competes with the model for the GPU
            guard force || Date().timeIntervalSince(shown) > 0.08 else { return }
            shown = Date(); last { $0.thinking = think; $0.text = text; $0.thinkingSeconds = thought }
        }
        do {
            for try await p in engine.answer(msgs, effort: d.string(forKey: "effort") ?? "high") {
                switch p {
                case .thinking(let s): if think.isEmpty { start = Date() }; think += s; show()
                case .text(let s): if thought == nil, !think.isEmpty { thought = Date().timeIntervalSince(start) }; text += s; show()
                case .done(let n, let v, let ctx, let full):
                    show(true); edit(id, save: false) { $0.context = ctx }
                    last { $0.tokens = n; $0.speed = v; if full { $0.note = "The chat is full. Start a new one to go on." } else if dropped { $0.note = "The oldest messages no longer fit and were left out." } }
                }
            }
            show(true); if Task.isCancelled { last { $0.note = "Stopped." } }
        } catch {
            show(true); let stopped = Task.isCancelled || (error as? URLError)?.code == .cancelled
            last { $0.note = stopped ? "Stopped." : error.localizedDescription }
        }
        edit(id) { $0.updated = Date() }
    }

    /// Keeps the newest messages that fit into the model's 16,384 tokens and leaves room for the answer.
    static func fit(_ h: [Message], instructions: String) -> ([[String: String]], Bool) {
        var room = Int(Double(16384 - 5000) * 3.2) - instructions.count, keep: [[String: String]] = [], dropped = false
        for m in h.reversed() {
            let t = m.fromUser ? m.forModel : m.text
            if !m.fromUser && t.isEmpty { continue }
            if t.count > room && !keep.isEmpty { dropped = true; break }
            room -= t.count; keep.insert(["role": m.fromUser ? "user" : "assistant", "content": t], at: 0)
        }
        while let f = keep.first, f["role"] == "assistant" { keep.removeFirst() }
        if !instructions.isEmpty { keep.insert(["role": "system", "content": instructions], at: 0) }
        return (keep, dropped)
    }
}
