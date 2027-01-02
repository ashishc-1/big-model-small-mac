import SwiftUI

/// The parts of Markdown that models write, as native views. No web view, so it stays light.
enum Block: Equatable {
    case text(String), heading(Int, String), code(String, String), quote(String), rule
    case list([Item]), table([[String]])
    struct Item: Equatable { var depth: Int, mark: String, text: String }

    static func parse(_ s: String) -> [Block] {
        var out: [Block] = [], para: [String] = [], items: [Item] = []
        func flush() {
            if !para.isEmpty { out.append(.text(para.joined(separator: "\n"))); para = [] }
            if !items.isEmpty { out.append(.list(items)); items = [] }
        }
        let lines = s.components(separatedBy: "\n"); var i = 0
        while i < lines.count {
            let raw = lines[i], l = raw.trimmingCharacters(in: .whitespaces); i += 1
            if l.hasPrefix("```") {
                flush(); let lang = l.dropFirst(3).trimmingCharacters(in: .whitespaces), pad = raw.prefix { $0 == " " }.count; var code: [String] = []
                while i < lines.count, !lines[i].trimmingCharacters(in: .whitespaces).hasPrefix("```") {
                    let c = lines[i]; code.append(String(c.dropFirst(min(pad, c.prefix { $0 == " " }.count)))); i += 1
                }
                i += 1; out.append(.code(lang, code.joined(separator: "\n"))); continue
            }
            if l.isEmpty { // a blank line inside a list does not end it
                let next = i < lines.count ? lines[i] : ""
                if !items.isEmpty, item(next) != nil || next.hasPrefix("  ") { continue }
                flush(); continue
            }
            if l.allSatisfy({ $0 == "-" || $0 == "*" || $0 == "_" }), l.count >= 3 { flush(); out.append(.rule); continue }
            if let h = l.range(of: "^#{1,6} ", options: .regularExpression) { flush(); out.append(.heading(l.distance(from: l.startIndex, to: h.upperBound) - 1, String(l[h.upperBound...]))); continue }
            if l.hasPrefix("|"), i < lines.count, lines[i].contains("-"), lines[i].trimmingCharacters(in: .whitespaces).allSatisfy({ "|-: ".contains($0) }) {
                flush(); var rows = [cells(l)]; i += 1
                while i < lines.count, lines[i].trimmingCharacters(in: .whitespaces).hasPrefix("|") { rows.append(cells(lines[i])); i += 1 }
                let n = rows[0].count; out.append(.table(rows.map { Array(($0 + Array(repeating: "", count: n)).prefix(n)) })); continue
            }
            if l.hasPrefix(">") {
                flush(); var q = [String(l.dropFirst()).trimmingCharacters(in: .whitespaces)]
                while i < lines.count, lines[i].trimmingCharacters(in: .whitespaces).hasPrefix(">") { q.append(String(lines[i].trimmingCharacters(in: .whitespaces).dropFirst()).trimmingCharacters(in: .whitespaces)); i += 1 }
                out.append(.quote(q.joined(separator: "\n"))); continue
            }
            if let it = item(raw) { if !para.isEmpty { flush() }; items.append(it); continue }
            if !items.isEmpty, raw.hasPrefix("  ") { items[items.count - 1].text += "\n" + l; continue }
            if !items.isEmpty { flush() }
            para.append(l)
        }
        flush(); return out
    }
    private static func item(_ raw: String) -> Item? {
        guard let r = raw.range(of: #"^\s*([-*+•]|\d{1,3}[.)]) +"#, options: .regularExpression) else { return nil }
        let head = raw[r], depth = min(4, head.prefix { $0 == " " || $0 == "\t" }.count / 2), m = head.trimmingCharacters(in: .whitespaces)
        return Item(depth: depth, mark: m.first!.isNumber ? m : (depth == 0 ? "•" : "◦"), text: String(raw[r.upperBound...]))
    }
    private static func cells(_ l: String) -> [String] {
        var t = l.trimmingCharacters(in: .whitespaces); if t.hasPrefix("|") { t.removeFirst() }; if t.hasSuffix("|") { t.removeLast() }
        return t.replacingOccurrences(of: "\\|", with: "\u{1}").components(separatedBy: "|").map { $0.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "\u{1}", with: "|") }
    }
}

/// Turns the simple LaTeX that models use into readable text. Not a typesetter.
func readableMath(_ s: String) -> String {
    guard s.contains("\\") || s.contains("$$") else { return s }
    var t = s
    for d in ["\\(", "\\)", "\\[", "\\]", "$$", "\\left", "\\right", "\\displaystyle", "\\,", "\\;", "\\!"] { t = t.replacingOccurrences(of: d, with: "") }
    for _ in 0..<3 {
        t = t.replacingOccurrences(of: #"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}"#, with: "($1)/($2)", options: .regularExpression)
        t = t.replacingOccurrences(of: #"\\sqrt\{([^{}]*)\}"#, with: "√($1)", options: .regularExpression)
        t = t.replacingOccurrences(of: #"\\(?:text|mathrm|mathbf|boxed|operatorname|textbf|mathit)\{([^{}]*)\}"#, with: "$1", options: .regularExpression)
    }
    t = t.replacingOccurrences(of: #"\((\w+)\)/\((\w+)\)"#, with: "$1/$2", options: .regularExpression)
    let sup = Array("⁰¹²³⁴⁵⁶⁷⁸⁹"), sub = Array("₀₁₂₃₄₅₆₇₈₉")
    for (mark, set) in [("\\^", sup), ("_", sub)] {
        for n in 0...9 { t = t.replacingOccurrences(of: "(?<=[A-Za-z0-9)])\(mark)(?:\\{\(n)\\}|\(n)(?![0-9A-Za-z_]))", with: String(set[n]), options: .regularExpression) }
    }
    for (a, b) in [("times", "×"), ("cdot", "·"), ("div", "÷"), ("pm", "±"), ("leq", "≤"), ("geq", "≥"), ("neq", "≠"), ("le", "≤"), ("ge", "≥"), ("ne", "≠"), ("approx", "≈"), ("equiv", "≡"), ("infty", "∞"), ("rightarrow", "→"), ("to", "→"), ("Rightarrow", "⇒"), ("implies", "⇒"), ("ldots", "…"), ("dots", "…"), ("cdots", "…"), ("sum", "∑"), ("prod", "∏"), ("int", "∫"), ("partial", "∂"), ("in", "∈"), ("circ", "°"), ("quad", "  "), ("qquad", "   "),
                   ("alpha", "α"), ("beta", "β"), ("gamma", "γ"), ("delta", "δ"), ("Delta", "Δ"), ("epsilon", "ε"), ("theta", "θ"), ("lambda", "λ"), ("mu", "μ"), ("pi", "π"), ("rho", "ρ"), ("sigma", "σ"), ("phi", "φ"), ("omega", "ω"), ("Omega", "Ω")] {
        t = t.replacingOccurrences(of: "\\\\\(a)(?![A-Za-z])", with: b, options: .regularExpression)
    }
    for c in ["$", "%", "&", "#", "{", "}"] { t = t.replacingOccurrences(of: "\\" + c, with: c) }
    return t
}

func inline(_ s: String) -> AttributedString {
    // code spans keep their backslashes
    let parts = s.components(separatedBy: "`"), t = parts.enumerated().map { $0.offset % 2 == 0 ? readableMath($0.element) : $0.element }.joined(separator: "`")
    return (try? AttributedString(markdown: t, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace, failurePolicy: .returnPartiallyParsedIfPossible))) ?? AttributedString(t)
}

struct MarkdownView: View, Equatable {
    let text: String
    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            ForEach(Array(Block.parse(text).enumerated()), id: \.offset) { BlockView(block: $0.element).equatable() }
        }
        .textSelection(.enabled)
    }
}

struct BlockView: View, Equatable {
    let block: Block
    var body: some View {
        switch block {
        case .text(let s): Text(inline(s)).lineSpacing(4).fixedSize(horizontal: false, vertical: true)
        case .heading(let n, let s): Text(inline(s)).font(n <= 1 ? .title2.weight(.semibold) : n == 2 ? .title3.weight(.semibold) : .headline).padding(.top, 5).accessibilityAddTraits(.isHeader)
        case .quote(let s): Text(inline(s)).lineSpacing(4).foregroundStyle(.secondary).padding(.leading, 13).overlay(alignment: .leading) { Capsule().fill(.quaternary).frame(width: 3) }
        case .rule: Divider().padding(.vertical, 4)
        case .code(let lang, let s): CodeView(lang: lang, code: s)
        case .list(let items):
            VStack(alignment: .leading, spacing: 6) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, i in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(i.mark).foregroundStyle(.secondary).monospacedDigit().frame(minWidth: 15, alignment: .trailing)
                        Text(inline(i.text)).lineSpacing(4).fixedSize(horizontal: false, vertical: true)
                    }.padding(.leading, CGFloat(i.depth) * 20)
                }
            }
        case .table(let rows):
            TableView(rows: rows)
        }
    }
}

/// A table whose long cells wrap. It scrolls sideways only when the columns would get too narrow.
struct TableView: View {
    let rows: [[String]]
    @State private var width: CGFloat = 660
    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            Columns(count: rows[0].count, width: width) {
                ForEach(Array(rows.joined().enumerated()), id: \.offset) { n, c in Text(inline(c)).fontWeight(n < rows[0].count ? .semibold : .regular).lineSpacing(2) }
                Rectangle().fill(.separator)
            }.padding(.vertical, 2)
        }.onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
    }

    /// Places the cells row by row. The last view is the line under the first row.
    private struct Columns: Layout {
        let count: Int, width: CGFloat
        private let gap: CGFloat = 20, space: CGFloat = 9, least: CGFloat = 110

        private func measure(_ v: Subviews) -> (widths: [CGFloat], heights: [CGFloat]) {
            let cells = v.count - 1; var w = [CGFloat](repeating: 0, count: count)
            for i in 0..<cells { w[i % count] = max(w[i % count], v[i].sizeThatFits(.unspecified).width.rounded(.up)) }
            // the widest columns give way first
            let room = width - gap * CGFloat(count - 1)
            if w.reduce(0, +) > room {
                var left = room, n = CGFloat(count), cap = least
                for x in w.sorted() { if x <= left / n { left -= x; n -= 1 } else { cap = max(least, (left / n).rounded(.down)); break } }
                w = w.map { min($0, cap) }
            }
            let h = stride(from: 0, to: cells, by: count).map { r in (0..<count).map { v[r + $0].sizeThatFits(.init(width: w[$0], height: nil)).height }.max()! }
            return (w, h)
        }
        func sizeThatFits(proposal: ProposedViewSize, subviews v: Subviews, cache: inout ()) -> CGSize {
            let m = measure(v); return .init(width: m.widths.reduce(0, +) + gap * CGFloat(count - 1), height: m.heights.reduce(0, +) + space * (CGFloat(m.heights.count) - 0.5))
        }
        func placeSubviews(in b: CGRect, proposal: ProposedViewSize, subviews v: Subviews, cache: inout ()) {
            let m = measure(v); var y = b.minY
            for (r, h) in m.heights.enumerated() {
                var x = b.minX
                for c in 0..<count { v[r * count + c].place(at: .init(x: x, y: y), proposal: .init(width: m.widths[c], height: h)); x += m.widths[c] + gap }
                y += h + space
                if r == 0 { v[v.count - 1].place(at: .init(x: b.minX, y: y - space / 2), proposal: .init(width: b.width, height: 1)); y += space / 2 }
            }
        }
    }
}

struct CodeView: View {
    let lang: String, code: String
    @State private var copied = false
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(lang.isEmpty ? "Code" : lang).font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button(copied ? "Copied" : "Copy") {
                    NSPasteboard.general.clearContents(); NSPasteboard.general.setString(code, forType: .string); copied = true
                    Task { try? await Task.sleep(for: .seconds(1.5)); copied = false }
                }.buttonStyle(.borderless).font(.caption)
            }.padding(.horizontal, 13).padding(.top, 8)
            ScrollView(.horizontal, showsIndicators: false) {
                Text(code).font(.system(size: 12.5, design: .monospaced)).lineSpacing(3).fixedSize().padding(.horizontal, 13).padding(.top, 6).padding(.bottom, 12)
            }
        }
        .background(Color(nsColor: .textBackgroundColor).opacity(0.6), in: .rect(cornerRadius: 9))
        .overlay { RoundedRectangle(cornerRadius: 9).strokeBorder(.separator, lineWidth: 1) }
    }
}
