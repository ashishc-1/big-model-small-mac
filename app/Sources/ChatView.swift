import SwiftUI

struct Sidebar: View {
    @Environment(Store.self) private var store
    @Environment(Engine.self) private var engine
    @State private var search = ""
    @State private var renaming: UUID?
    @State private var name = ""

    private var groups: [(String, [Chat])] {
        let c = Calendar.current, q = search.trimmingCharacters(in: .whitespaces)
        let f = q.isEmpty ? store.chats : store.chats.filter { $0.title.localizedCaseInsensitiveContains(q) || $0.messages.contains { $0.text.localizedCaseInsensitiveContains(q) } }
        let week = c.date(byAdding: .day, value: -7, to: Date())!
        return [("Today", f.filter { c.isDateInToday($0.updated) }), ("Yesterday", f.filter { c.isDateInYesterday($0.updated) }),
                ("Last 7 days", f.filter { !c.isDateInToday($0.updated) && !c.isDateInYesterday($0.updated) && $0.updated > week }), ("Older", f.filter { $0.updated <= week && !c.isDateInYesterday($0.updated) })].filter { !$0.1.isEmpty }
    }
    var body: some View {
        @Bindable var store = store
        List(selection: $store.selected) {
            ForEach(groups, id: \.0) { g in
                Section(g.0) {
                    ForEach(g.1) { c in
                        Text(c.title).lineLimit(1).tag(c.id)
                            .contextMenu {
                                Button("Rename…") { name = c.title; renaming = c.id }
                                Button("Copy as Text") { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(c.messages.map { ($0.fromUser ? "You: " : "Model: ") + $0.text }.joined(separator: "\n\n"), forType: .string) }
                                Divider(); Button("Move to Trash", role: .destructive) { store.delete(c.id) }
                            }
                    }
                }
            }
        }
        .searchable(text: $search, placement: .sidebar, prompt: "Search chats")
        .overlay { if store.chats.isEmpty { Text("Your chats appear here").font(.callout).foregroundStyle(.tertiary) } else if groups.isEmpty { Text("No chats found").font(.callout).foregroundStyle(.tertiary) } }
        .safeAreaInset(edge: .bottom, spacing: 0) { ModelStatus().padding(12) }
        .onDeleteCommand { if let s = store.selected { store.delete(s) } }
        .alert("Rename chat", isPresented: .init(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField("Name", text: $name); Button("Cancel", role: .cancel) {}; Button("Rename") { if let r = renaming { store.rename(r, name) } }
        }
    }
}

struct ModelStatus: View {
    @Environment(Engine.self) private var engine
    @Environment(Store.self) private var store
    private var line: String {
        switch engine.state {
        case .asleep: engine.installed || Engine.packaged == nil ? "Off, using no memory" : "Not downloaded yet"
        case .loading: "Starting, about 10 seconds"
        case .ready: (engine.generating ? "Writing" : "Ready") + (engine.memoryGB > 0.5 ? String(format: " · up to %.1f GB", engine.memoryGB) : "")
        case .failed(let why): why
        }
    }
    private var color: Color { switch engine.state { case .ready: .green; case .loading: .orange; case .failed: .red; case .asleep: .secondary } }
    private var running: Bool { engine.state == .ready || engine.state == .loading }
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline, spacing: 9) {
                Circle().fill(color).frame(width: 8, height: 8)
                VStack(alignment: .leading, spacing: 2) {
                    Text(engine.model.name).font(.callout.weight(.medium)).lineLimit(1)
                    Text(line).font(.caption).foregroundStyle(.secondary).monospacedDigit().lineLimit(4).fixedSize(horizontal: false, vertical: true)
                }
            }
            Button {
                if running { store.stop(); engine.sleep() } else { Task { _ = await engine.wake() } }
            } label: { Label(running ? "Shut Down" : "Start", systemImage: "power").frame(maxWidth: .infinity) }
                .controlSize(.large).modifier(StartStyle(running: running)).disabled(!engine.installed && Engine.packaged != nil)
                .help(running ? "Stops the model and frees its memory (⇧⌘R)" : "Loads the model so that it is ready to answer (⌘R)")
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// Start stands out, Shut Down stays quiet.
private struct StartStyle: ViewModifier {
    let running: Bool
    func body(content: Content) -> some View { if running { content.buttonStyle(.bordered) } else { content.buttonStyle(.borderedProminent) } }
}

struct ChatView: View {
    @Environment(Store.self) private var store
    @Environment(Engine.self) private var engine
    @State private var atEnd = true
    @State private var position = ScrollPosition(edge: .bottom)
    @State private var focus = 0

    var body: some View {
        VStack(spacing: 0) {
            if let c = store.current {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 26) {
                        ForEach(c.messages) { m in
                            MessageView(message: m, writing: store.writingIn == c.id && m.id == c.messages.last?.id, waiting: engine.state == .loading, isLast: m.id == c.messages.last?.id, again: { store.again(engine: engine) }).equatable()
                        }
                    }
                    .frame(maxWidth: 720).padding(.horizontal, 28).padding(.top, 22).padding(.bottom, 18).frame(maxWidth: .infinity)
                }
                .scrollPosition($position)
                .onScrollGeometryChange(for: Bool.self) { $0.contentOffset.y + $0.containerSize.height >= $0.contentSize.height + $0.contentInsets.bottom - 60 } action: { _, v in atEnd = v }
                .onScrollGeometryChange(for: CGFloat.self) { $0.contentSize.height } action: { old, new in if new > old, atEnd { position.scrollTo(edge: .bottom) } }
                .onChange(of: c.messages.count) { atEnd = true; position.scrollTo(edge: .bottom) }
                .overlay(alignment: .bottom) {
                    if !atEnd { Button { atEnd = true; position.scrollTo(edge: .bottom) } label: { Image(systemName: "arrow.down").font(.system(size: 12, weight: .semibold)).frame(width: 30, height: 30).background(.regularMaterial, in: .circle).overlay { Circle().strokeBorder(.separator) } }.buttonStyle(.plain).padding(.bottom, 8).accessibilityLabel("Go to the end") }
                }
                .id(c.id)
            } else {
                Spacer()
                VStack(spacing: 9) {
                    Text("What do you want to know?").font(.system(size: 27, weight: .semibold))
                    Text("Runs on this Mac. Your chats stay here.").foregroundStyle(.secondary)
                }.padding(.bottom, 26)
            }
            Composer(focus: focus).frame(maxWidth: 760).padding(.horizontal, 20).padding(.bottom, 16)
            if store.current == nil { Spacer(); Spacer() }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .windowBackgroundColor))
        .navigationTitle(store.current?.title ?? "New chat")
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                if let n = store.current?.context, n > 8000 { Text("\(Int(min(100, Double(n) / 163.84)))% full").font(.caption).foregroundStyle(.secondary).help("How much of the model's memory for one chat is used") }
                Button { store.newChat(); focus += 1 } label: { Label("New chat", systemImage: "square.and.pencil") }.help("New chat (⌘N)")
            }
        }
        .onChange(of: store.selected) { focus += 1 }
        .onAppear { focus += 1 }
    }
}

struct MessageView: View, Equatable {
    let message: Message, writing: Bool, waiting: Bool, isLast: Bool
    let again: () -> Void
    @State private var open = false
    @State private var hover = false
    @State private var copied = false
    nonisolated static func == (a: Self, b: Self) -> Bool { a.message == b.message && a.writing == b.writing && a.isLast == b.isLast && (!a.writing || a.waiting == b.waiting) }

    var body: some View {
        if message.fromUser {
            HStack {
                Spacer(minLength: 90)
                VStack(alignment: .trailing, spacing: 7) {
                    ForEach(Array((message.files ?? []).enumerated()), id: \.offset) { Label($0.element.name, systemImage: "doc.text").font(.callout).padding(.horizontal, 10).padding(.vertical, 6).background(.quaternary.opacity(0.5), in: .rect(cornerRadius: 8)) }
                    if !message.text.isEmpty { Text(message.text).lineSpacing(3).textSelection(.enabled).padding(.horizontal, 14).padding(.vertical, 9).background(Color.accentColor.opacity(0.14), in: .rect(cornerRadius: 16)) }
                }
            }
        } else {
            VStack(alignment: .leading, spacing: 11) {
                if !message.thinking.isEmpty || writing && message.text.isEmpty { thinking }
                if !message.text.isEmpty { MarkdownView(text: message.text).equatable() }
                if let n = message.note { Label(n, systemImage: "info.circle").font(.callout).foregroundStyle(.secondary).textSelection(.enabled) }
                if !writing { footer }
            }
            .frame(maxWidth: .infinity, alignment: .leading).contentShape(.rect).onHover { hover = $0 }
        }
    }

    private var thinking: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button { open.toggle() } label: {
                HStack(spacing: 6) {
                    Text(title); if !message.thinking.isEmpty { Image(systemName: "chevron.right").font(.system(size: 9, weight: .bold)).rotationEffect(.degrees(open ? 90 : 0)) }
                }.foregroundStyle(.secondary).font(.callout).contentShape(.rect)
            }.buttonStyle(.plain).disabled(message.thinking.isEmpty).accessibilityHint(open ? "Hides the thinking" : "Shows the thinking")
            if open { Text(message.thinking).font(.callout).lineSpacing(3).foregroundStyle(.secondary).textSelection(.enabled).padding(.leading, 13).overlay(alignment: .leading) { Capsule().fill(.quaternary).frame(width: 3) } }
        }
    }
    private var title: String {
        if writing, message.text.isEmpty {
            if message.thinking.isEmpty { return waiting ? "Starting the model…" : "Reading…" }
            return "Thinking… \(message.thinking.split(whereSeparator: \.isWhitespace).count) words"
        }
        guard let s = message.thinkingSeconds else { return "Thinking" }
        return s < 60 ? "Thought for \(max(1, Int(s))) s" : "Thought for \(Int(s) / 60) min \(Int(s) % 60) s"
    }
    private var footer: some View {
        HStack(spacing: 14) {
            Button { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(message.text, forType: .string); copied = true; Task { try? await Task.sleep(for: .seconds(1.5)); copied = false } } label: { Label(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc") }.disabled(message.text.isEmpty)
            if isLast { Button(action: again) { Label("Try again", systemImage: "arrow.clockwise") } }
            if let v = message.speed, let n = message.tokens, v > 0 { Text(String(format: "%.1f tokens per second · %d tokens", v, n)).monospacedDigit() }
        }
        .font(.caption).foregroundStyle(.secondary).buttonStyle(.borderless).opacity(hover || isLast ? 1 : 0)
    }
}
