import CryptoKit
import Foundation
import Observation

/// Fetches a large file, continues where it stopped, and checks it before it counts as complete.
@MainActor @Observable final class Downloader {
    struct Item: Sendable { let url: URL, bytes: Int64, sha256: String, to: URL
        var part: URL { to.appendingPathExtension("part") }
    }
    enum State: Equatable { case idle, running, checking, stopped(String?), done }

    private(set) var state = State.idle
    private(set) var have: Int64 = 0      // bytes on the disk, or bytes checked while checking
    private(set) var speed = 0.0          // bytes per second
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var mark = (time: Date(), have: Int64(0))
    /// Free space that must be left over next to the finished file.
    nonisolated static let spare: Int64 = 4_000_000_000

    nonisolated static func size(_ u: URL) -> Int64 { ((try? FileManager.default.attributesOfItem(atPath: u.path))?[.size] as? NSNumber)?.int64Value ?? 0 }
    nonisolated static func free(near u: URL) -> Int64 {
        var d = u; while !FileManager.default.fileExists(atPath: d.path), d.path != "/" { d.deleteLastPathComponent() }
        return (try? d.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?.volumeAvailableCapacityForImportantUsage ?? 0
    }

    /// Shows what an earlier try has left.
    func look(_ i: Item) { if task == nil { have = Self.size(i.part) } }

    func start(_ i: Item, finished: @escaping @MainActor () -> Void) {
        guard task == nil else { return }
        state = .running; speed = 0
        task = Task {
            let busy = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .idleSystemSleepDisabled], reason: "Downloading the model")
            let end = await run(i)
            ProcessInfo.processInfo.endActivity(busy)
            task = nil; state = end; speed = 0
            if end == .done { finished() }
        }
    }
    func stop() { task?.cancel() }

    private func run(_ i: Item) async -> State {
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: i.to.deletingLastPathComponent(), withIntermediateDirectories: true)
            if !fm.fileExists(atPath: i.part.path) { guard fm.createFile(atPath: i.part.path, contents: nil) else { return .stopped("The model folder cannot be written to.") } }
        } catch { return .stopped("The model folder cannot be written to.") }
        have = Self.size(i.part)
        let missing = i.bytes - have + Self.spare - Self.free(near: i.to)
        if have < i.bytes, missing > 0 { return .stopped("There is not enough free space. Free up about \(Self.gb(missing + 500_000_000)) more and try again.") }

        var failures = 0
        while have < i.bytes {
            let before = have; mark = (Date(), have)
            do { try await Transfer(i, from: have) { n in Task { @MainActor in self.progress(n) } }.run() }
            catch let e as Stop { have = Self.size(i.part); return .stopped(e.text) }
            catch {
                have = Self.size(i.part)
                if Task.isCancelled { return .stopped(nil) }
                failures = have > before ? 1 : failures + 1
                if failures > 6 { return .stopped("The connection was lost. What has arrived is kept.") }
                speed = 0; try? await Task.sleep(for: .seconds(min(30, 1 << failures)))
                if Task.isCancelled { return .stopped(nil) }
            }
            have = Self.size(i.part)
        }

        state = .checking; speed = 0; have = 0
        let part = i.part
        let check = Task.detached(priority: .userInitiated) { try Self.hash(part) { n in Task { @MainActor in if self.state == .checking { self.have = max(self.have, n) } } } }
        let sum = try? await withTaskCancellationHandler { try await check.value } onCancel: { check.cancel() }
        if Task.isCancelled { have = Self.size(part); return .stopped(nil) }
        guard let sum else { have = Self.size(part); return .stopped("The file could not be read.") }
        guard sum == i.sha256 else { try? fm.removeItem(at: part); have = 0; return .stopped("The file arrived damaged and was removed. Please download it again.") }
        do { try? fm.removeItem(at: i.to); try fm.moveItem(at: part, to: i.to) } catch { return .stopped("The model folder cannot be written to.") }
        have = i.bytes; return .done
    }

    private func progress(_ n: Int64) {
        guard state == .running, n > have else { return }
        have = n
        let t = Date().timeIntervalSince(mark.time)
        if t >= 1 { let v = Double(n - mark.have) / t; speed = speed == 0 ? v : speed * 0.8 + v * 0.2; mark = (Date(), n) }
    }

    nonisolated static func gb(_ n: Int64) -> String { String(format: "%.1f GB", Double(max(0, n)) / 1e9) }

    nonisolated static func hash(_ u: URL, _ progress: (Int64) -> Void) throws -> String {
        let f = try FileHandle(forReadingFrom: u); defer { try? f.close() }
        _ = fcntl(f.fileDescriptor, F_NOCACHE, 1)
        var h = SHA256(), n: Int64 = 0, shown: Int64 = 0, more = true
        while more {
            try Task.checkCancellation()
            try autoreleasepool {
                guard let d = try f.read(upToCount: 8 << 20), !d.isEmpty else { more = false; return }
                h.update(data: d); n += Int64(d.count)
            }
            if n - shown > 200_000_000 { shown = n; progress(n) }
        }
        return h.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// A problem that trying again at once will not solve.
    struct Stop: Error { let text: String }
}

/// One connection, which appends what arrives to the unfinished file.
private final class Transfer: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let item: Downloader.Item, progress: @Sendable (Int64) -> Void, start: Int64
    private var file: FileHandle?, at: Int64, shown = Date.distantPast, problem: Error?
    private var end: CheckedContinuation<Void, Error>?

    init(_ i: Downloader.Item, from: Int64, progress: @escaping @Sendable (Int64) -> Void) { item = i; start = from; at = from; self.progress = progress }

    func run() async throws {
        let f = try FileHandle(forWritingTo: item.part); file = f; defer { try? f.close() }
        try f.seek(toOffset: UInt64(start))
        let c = URLSessionConfiguration.ephemeral; c.timeoutIntervalForRequest = 30; c.timeoutIntervalForResource = 7 * 86400; c.urlCache = nil
        let s = URLSession(configuration: c, delegate: self, delegateQueue: nil); defer { s.finishTasksAndInvalidate() }
        var r = URLRequest(url: item.url); r.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        if start > 0 { r.setValue("bytes=\(start)-", forHTTPHeaderField: "Range") }
        let t = s.dataTask(with: r)
        try await withTaskCancellationHandler { try await withCheckedThrowingContinuation { end = $0; t.resume() } } onCancel: { t.cancel() }
    }

    func urlSession(_ s: URLSession, dataTask: URLSessionDataTask, didReceive r: URLResponse, completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        let h = r as? HTTPURLResponse, other = Downloader.Stop(text: "The file on the server is not the expected one. There may be a newer version of this app.")
        switch h?.statusCode ?? 0 {
        case 206: if h?.value(forHTTPHeaderField: "Content-Range") != "bytes \(start)-\(item.bytes - 1)/\(item.bytes)" { problem = other }
        case 200:
            if r.expectedContentLength != item.bytes { problem = other }
            else if start > 0 { do { try file?.truncate(atOffset: 0); at = 0 } catch { problem = error } } // the server starts over
        case 404, 410, 416: problem = other
        case 401, 403: problem = Downloader.Stop(text: "The server refused the download. Please try again later.")
        default: problem = URLError(.badServerResponse)
        }
        completionHandler(problem == nil ? .allow : .cancel)
    }
    func urlSession(_ s: URLSession, dataTask t: URLSessionDataTask, didReceive d: Data) {
        guard problem == nil else { return }
        do {
            guard at + Int64(d.count) <= item.bytes else { throw Downloader.Stop(text: "The server sent more than expected.") }
            try file?.write(contentsOf: d); at += Int64(d.count)
        } catch let e as Downloader.Stop { problem = e; t.cancel(); return }
        catch { problem = Downloader.Stop(text: "The file could not be written. Is the disk full?"); t.cancel(); return }
        if Date().timeIntervalSince(shown) > 0.25 { shown = Date(); progress(at) }
    }
    func urlSession(_ s: URLSession, task: URLSessionTask, didCompleteWithError e: Error?) {
        if let x = problem ?? e { end?.resume(throwing: x) } else { end?.resume() }
        end = nil
    }
}
