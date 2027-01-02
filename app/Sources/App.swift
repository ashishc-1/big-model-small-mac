import SwiftUI

final class Delegate: NSObject, NSApplicationDelegate {
    var engine: Engine?
    func applicationShouldTerminateAfterLastWindowClosed(_ s: NSApplication) -> Bool { true } // closing the window gives the memory back
    func applicationWillTerminate(_ n: Notification) { MainActor.assumeIsolated { engine?.stopProcess() } }
}

@main struct LocalLLM: App {
    @NSApplicationDelegateAdaptor(Delegate.self) private var delegate
    @State private var engine = Engine()
    @State private var store = Store()
    @State private var loader = Downloader()

    init() { // the engine lends more of its reading buffer to the cache now, so the same totals need smaller fixed parts
        let d = UserDefaults.standard
        if let new = [1500: 900, 2500: 1850, 3500: 2850][d.integer(forKey: "cache")] { d.set(new, forKey: "cache") }
    }
    @AppStorage("loadAtStart") private var loadAtStart = true

    var body: some Scene {
        Window("Local LLM", id: "main") {
            NavigationSplitView { Sidebar().navigationSplitViewColumnWidth(min: 200, ideal: 235, max: 330) } detail: { if engine.installed || Engine.packaged == nil { ChatView() } else { SetupView() } }
                .frame(minWidth: 640, minHeight: 440)
                .environment(engine).environment(store).environment(loader)
                .onAppear { delegate.engine = engine; if loadAtStart, engine.installed || Engine.packaged == nil { Task { _ = await engine.wake() } } }
        }
        .defaultSize(width: 1040, height: 720)
        .commands {
            CommandGroup(replacing: .newItem) { Button("New Chat") { store.newChat() }.keyboardShortcut("n") }
            CommandMenu("Model") {
                Button("Start") { Task { _ = await engine.wake() } }.keyboardShortcut("r").disabled(engine.state == .ready || engine.state == .loading || !engine.installed && Engine.packaged != nil)
                Button("Shut Down") { store.stop(); engine.sleep() }.keyboardShortcut("r", modifiers: [.command, .shift]).disabled(engine.state != .ready && engine.state != .loading)
                Divider(); Button("Show Log") { NSWorkspace.shared.open(Engine.log) }
            }
        }
        Settings { SettingsView().environment(engine).environment(loader) }
    }
}

struct SettingsView: View {
    @Environment(Engine.self) private var engine
    @Environment(Downloader.self) private var loader
    @AppStorage("model") private var model = "mistral"
    @AppStorage("cache") private var cache = 1850
    @AppStorage("fast") private var fast = false
    @AppStorage("sleepAfter") private var sleepAfter = 0
    @AppStorage("loadAtStart") private var loadAtStart = true
    @AppStorage("instructions") private var instructions = ""
    @AppStorage("root") private var root = ""
    @AppStorage("models") private var models = ""
    @State private var deleting = false
    @State private var picking = false
    @State private var changed = false

    var body: some View {
        Form {
            Section {
                Picker("Model", selection: $model) { ForEach(Engine.available) { Text("\($0.name): \($0.detail.lowercased())").tag($0.id) } }
                Picker("Memory", selection: $cache) { Text("Light, about 7 GB").tag(900); Text("Balanced, about 8 GB").tag(1850); Text("Fast, about 9 GB").tag(2850) }.disabled(model == "flash")
                Picker("Speed", selection: $fast) { Text("Accurate").tag(false); Text("Faster, slightly less accurate").tag(true) }.disabled(model == "flash")
                if changed, engine.state == .ready { HStack { Text("Takes effect when the model starts again.").foregroundStyle(.secondary); Spacer(); Button("Restart Now") { engine.sleep(); changed = false; Task { _ = await engine.wake() } }.disabled(engine.generating) } }
            }
            Section {
                Toggle("Start the model when the app opens", isOn: $loadAtStart)
                Picker("Shut the model down", selection: $sleepAfter) { Text("Only when I do it").tag(0); Text("After 15 idle minutes").tag(15); Text("After 1 idle hour").tag(60) }
            }
            Section("Instructions for every chat") { TextEditor(text: $instructions).font(.body).frame(height: 84).scrollContentBackground(.hidden).accessibilityLabel("Instructions for every chat") }
            if Engine.packaged != nil {
                Section {
                    LabeledContent("Model folder") { HStack { Text(models.isEmpty ? "In your Library folder" : models).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle); Button("Choose…") { picking = true }.disabled(busy); Button("Show") { if let m = Engine.modelsFolder { try? FileManager.default.createDirectory(at: m, withIntermediateDirectories: true); NSWorkspace.shared.open(m) } } } }
                    if !owns { LabeledContent("This model was already on your Mac") { Button("Stop Using It") { engine.forgetFolder(); loader.look(Engine.download) }.disabled(busy).help("The file stays where it is.") } } else {
                    LabeledContent("Downloaded model") { Button("Delete…", role: .destructive) { deleting = true }.disabled(busy || !engine.installed && loader.have == 0) }
                        .confirmationDialog("Delete the downloaded model?", isPresented: $deleting) { Button("Delete Model", role: .destructive) { engine.deleteModel(); loader.look(Engine.download) } } message: { Text("This frees up to 34 GB. Your chats stay. To use the app again, you download the model again.") }
                    }
                }
            } else { Section { LabeledContent("Model folder") { HStack { Text(Engine.root?.path(percentEncoded: false) ?? "Not found").foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle); Button("Choose…") { picking = true } } } } }
        }
        .formStyle(.grouped).frame(width: 520).fixedSize(horizontal: false, vertical: true)
        .onChange(of: model) { changed = true }.onChange(of: cache) { changed = true }.onChange(of: fast) { changed = true }
        .fileImporter(isPresented: $picking, allowedContentTypes: [.folder]) { if case .success(let u) = $0 {
            let p = u.path(percentEncoded: false).replacingOccurrences(of: "/$", with: "", options: .regularExpression)
            if Engine.packaged == nil { root = p } else { if engine.use(u) != nil { engine.sleep(); models = p; engine.refresh() }; loader.look(Engine.download) } // without a model in it, it is where the download goes
        } }
    }
    private var owns: Bool { _ = (models, engine.installed); return Engine.ownsModel }
    private var busy: Bool { loader.state == .running || loader.state == .checking || engine.state == .loading || engine.generating }
}
