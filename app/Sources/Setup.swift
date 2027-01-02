import SwiftUI
import UniformTypeIdentifiers

/// Shown until a model is there: one button that fetches it.
struct SetupView: View {
    @Environment(Engine.self) private var engine
    @Environment(Downloader.self) private var loader
    @State private var picking = false
    @State private var wrong: String?
    private var item: Downloader.Item { Engine.download }
    private var ram: Int { Int((Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824).rounded()) }

    var body: some View {
        VStack(spacing: 22) {
            VStack(spacing: 9) {
                Text(loader.state == .running || loader.state == .checking ? "Getting the model" : "One download, then it runs on this Mac").font(.system(size: 27, weight: .semibold)).multilineTextAlignment(.center)
                Text("Mistral 5 Nano is a \(size) file. After that you need no internet, and your chats never leave this Mac.").foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 430)
            }
            if ram < 16 {
                Label("This Mac has \(ram) GB of memory. The model needs 16 GB.", systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
            } else {
                controls.frame(width: 400)
            }
        }
        .padding(30).frame(maxWidth: .infinity, maxHeight: .infinity).background(Color(nsColor: .windowBackgroundColor))
        .navigationTitle("Setup").onAppear { loader.look(item) }
    }

    private var size: String { "\(Int((Double(item.bytes) / 1e9).rounded())) GB" }
    private func start() { loader.start(item) { engine.downloaded(); Task { _ = await engine.wake() } } }
    private var room: String {
        let free = Downloader.free(near: item.to), need = item.bytes + Downloader.spare
        return "\(Downloader.gb(free)) free on this Mac" + (free < need ? ", \(Downloader.gb(need)) needed" : "")
    }

    @ViewBuilder private var controls: some View {
        switch loader.state {
        case .running, .checking:
            VStack(alignment: .leading, spacing: 9) {
                ProgressView(value: min(1, Double(loader.have) / Double(item.bytes)))
                HStack { Text(line); Spacer(); Button("Pause") { loader.stop() }.controlSize(.small) }.font(.callout).foregroundStyle(.secondary).monospacedDigit()
                Text("You can keep using your Mac. If you quit, the download continues where it stopped.").font(.caption).foregroundStyle(.tertiary)
            }
        case .idle, .stopped, .done:
            VStack(spacing: 13) {
                if case .stopped(let why?) = loader.state { Label(why, systemImage: "exclamationmark.triangle").foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true) }
                Button(action: start) { Text(loader.have > 0 ? "Continue Download" : "Download Model").frame(minWidth: 170) }.buttonStyle(.borderedProminent).controlSize(.extraLarge).keyboardShortcut(.defaultAction)
                Text(loader.have > 0 ? "\(Downloader.gb(loader.have)) of \(Downloader.gb(item.bytes)) are here already" : room).font(.callout).foregroundStyle(.secondary).monospacedDigit()
                Text("From Hugging Face, made by ISTA-DASLab. By downloading you accept the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).").font(.caption).foregroundStyle(.tertiary).multilineTextAlignment(.center)
                Divider().padding(.top, 9)
                HStack(spacing: 10) { Text("Already have the model on this Mac?"); Button("Choose Its Folder…") { picking = true } }.padding(.top, 2)
                if let wrong { Label(wrong, systemImage: "exclamationmark.triangle").foregroundStyle(.orange).font(.callout).fixedSize(horizontal: false, vertical: true) }
            }
            .fileImporter(isPresented: $picking, allowedContentTypes: [.folder, UTType(filenameExtension: "gguf") ?? .data]) {
                if case .success(let u) = $0 { wrong = engine.use(u); if wrong == nil { Task { _ = await engine.wake() } } }
            }
        }
    }

    private var line: String {
        let of = "\(Downloader.gb(loader.have)) of \(Downloader.gb(item.bytes))"
        if loader.state == .checking { return "Checking the file, \(Int(100 * Double(loader.have) / Double(item.bytes)))%" }
        guard loader.speed > 50_000 else { return of + " · connecting…" }
        let s = Double(item.bytes - loader.have) / loader.speed
        let left = s < 90 ? "about a minute left" : s < 5400 ? "\(Int((s / 60).rounded())) min left" : String(format: "%.1f hours left", s / 3600)
        return "\(of) · \(Int((loader.speed / 1e6).rounded(.up))) MB/s · \(left)"
    }
}
