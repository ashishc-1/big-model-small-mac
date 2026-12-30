import SwiftUI
import PDFKit
import UniformTypeIdentifiers

/// A growing text field: Return sends, Shift-Return starts a new line.
struct GrowingText: NSViewRepresentable {
    @Binding var text: String
    @Binding var height: CGFloat
    var focus: Int
    var send: () -> Void

    final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: GrowingText; var focused = -1
        init(_ p: GrowingText) { parent = p }
        func textDidChange(_ n: Notification) { guard let v = n.object as? NSTextView else { return }; parent.text = v.string; measure(v) }
        func textView(_ v: NSTextView, doCommandBy s: Selector) -> Bool {
            guard s == #selector(NSResponder.insertNewline(_:)) else { return false }
            if NSApp.currentEvent?.modifierFlags.contains(.shift) == true { v.insertNewlineIgnoringFieldEditor(nil) } else { parent.send() }
            return true
        }
        func measure(_ v: NSTextView) {
            guard let c = v.textContainer, let l = v.layoutManager else { return }
            l.ensureLayout(for: c); let h = min(220, max(20, ceil(l.usedRect(for: c).height)))
            if abs(h - parent.height) > 0.5 { DispatchQueue.main.async { self.parent.height = h } }
        }
    }
    func makeCoordinator() -> Coordinator { Coordinator(self) }
    func makeNSView(context: Context) -> NSScrollView {
        let v = NSTextView(usingTextLayoutManager: false), s = NSScrollView()
        v.delegate = context.coordinator; v.font = .systemFont(ofSize: 14); v.isRichText = false; v.drawsBackground = false; v.allowsUndo = true
        v.isAutomaticQuoteSubstitutionEnabled = false; v.isAutomaticDashSubstitutionEnabled = false; v.textContainerInset = .zero; v.textContainer?.lineFragmentPadding = 0
        v.autoresizingMask = [.width]; v.isVerticallyResizable = true; v.textContainer?.widthTracksTextView = true; v.setAccessibilityLabel("Message")
        s.documentView = v; s.drawsBackground = false; s.hasVerticalScroller = true; s.scrollerStyle = .overlay; s.autohidesScrollers = true
        return s
    }
    func updateNSView(_ s: NSScrollView, context: Context) {
        guard let v = s.documentView as? NSTextView else { return }
        context.coordinator.parent = self
        if v.string != text { v.string = text; context.coordinator.measure(v) }
        if context.coordinator.focused != focus { context.coordinator.focused = focus; DispatchQueue.main.async { v.window?.makeFirstResponder(v) } }
    }
}

struct Composer: View {
    @Environment(Engine.self) private var engine
    @Environment(Store.self) private var store
    @AppStorage("effort") private var effort = "high"
    @State private var text = ""
    @State private var height: CGFloat = 20
    @State private var files: [Message.Attachment] = []
    @State private var picking = false
    @State private var problem: String?
    var focus: Int

    private var canSend: Bool { store.writingIn == nil && (!text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !files.isEmpty) }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if !files.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack { ForEach(Array(files.enumerated()), id: \.offset) { i, f in
                        HStack(spacing: 5) {
                            Image(systemName: "doc.text").foregroundStyle(.secondary); Text(f.name).lineLimit(1)
                            Button { files.remove(at: i) } label: { Image(systemName: "xmark.circle.fill") }.buttonStyle(.plain).foregroundStyle(.secondary).accessibilityLabel("Remove \(f.name)")
                        }.font(.callout).padding(.horizontal, 9).padding(.vertical, 5).background(.quaternary.opacity(0.6), in: .rect(cornerRadius: 7))
                    } }
                }
            }
            GrowingText(text: $text, height: $height, focus: focus, send: send).frame(height: height)
                .overlay(alignment: .topLeading) { if text.isEmpty { Text("Ask anything").font(.system(size: 14)).foregroundStyle(.tertiary).allowsHitTesting(false) } }
            HStack(spacing: 12) {
                Button { picking = true } label: { Image(systemName: "paperclip") }.buttonStyle(.borderless).help("Attach text files or PDFs").accessibilityLabel("Attach files")
                Picker("Thinking", selection: $effort) {
                    Text("Think briefly").tag("low"); Text("Think normally").tag("high"); if engine.model.id != "flash" { Text("Think deeply").tag("max") }
                }.pickerStyle(.menu).labelsHidden().fixedSize().buttonStyle(.borderless).help("More thinking gives better answers to hard questions and takes longer")
                if let problem { Text(problem).font(.caption).foregroundStyle(.red).lineLimit(2) }
                Spacer()
                if store.writingIn != nil {
                    Button { store.stop() } label: { Image(systemName: "stop.fill").font(.system(size: 11, weight: .bold)).frame(width: 28, height: 28).foregroundStyle(Color(nsColor: .windowBackgroundColor)).background(Color.primary, in: .circle) }
                        .buttonStyle(.plain).keyboardShortcut(".", modifiers: .command).help("Stop (⌘.)").accessibilityLabel("Stop")
                } else {
                    Button(action: send) { Image(systemName: "arrow.up").font(.system(size: 13, weight: .bold)).frame(width: 28, height: 28).background(canSend ? Color.accentColor : Color.secondary.opacity(0.25), in: .circle).foregroundStyle(.white) }
                        .buttonStyle(.plain).disabled(!canSend).help("Send (Return)").accessibilityLabel("Send")
                }
            }
        }
        .padding(.horizontal, 15).padding(.top, 14).padding(.bottom, 10)
        .background(Color(nsColor: .controlBackgroundColor), in: .rect(cornerRadius: 18))
        .overlay { RoundedRectangle(cornerRadius: 18).strokeBorder(.separator, lineWidth: 1) }
        .fileImporter(isPresented: $picking, allowedContentTypes: [.text, .sourceCode, .json, .pdf, .data], allowsMultipleSelection: true) { if case .success(let u) = $0 { add(u) } }
        .dropDestination(for: URL.self) { u, _ in add(u); return true }
    }

    private func send() {
        guard canSend else { return }
        problem = nil; store.send(text.trimmingCharacters(in: .whitespacesAndNewlines), files: files, engine: engine); text = ""; files = []
    }
    private func add(_ urls: [URL]) {
        problem = nil
        for u in urls {
            let open = u.startAccessingSecurityScopedResource(); defer { if open { u.stopAccessingSecurityScopedResource() } }
            let size = (try? u.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            let s: String? = u.pathExtension.lowercased() == "pdf" ? PDFDocument(url: u)?.string : (size < 4_000_000 ? try? String(contentsOf: u, encoding: .utf8) : nil)
            guard let s, !s.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { problem = "\(u.lastPathComponent) has no readable text."; continue }
            let room = 30_000 - files.reduce(0) { $0 + $1.text.count }
            guard room > 500 else { problem = "No room for more files in one message."; return }
            if s.count > room { problem = "\(u.lastPathComponent) is long. Only its first part was attached." }
            files.append(.init(name: u.lastPathComponent, text: String(s.prefix(room))))
        }
    }
}
