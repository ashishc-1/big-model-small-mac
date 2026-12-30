// Draws the app icon: a prompt caret inside a rounded square. usage: icon OUT.iconset
import AppKit
let out = CommandLine.arguments[1]; try? FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
for (pt, scale) in [(16, 1), (16, 2), (32, 1), (32, 2), (128, 1), (128, 2), (256, 1), (256, 2), (512, 1), (512, 2)] {
    let px = pt * scale, s = CGFloat(px)
    let r = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState(); NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: r)
    let box = NSRect(x: s * 0.1, y: s * 0.1, width: s * 0.8, height: s * 0.8), p = NSBezierPath(roundedRect: box, xRadius: s * 0.18, yRadius: s * 0.18)
    NSGradient(starting: NSColor(red: 0.13, green: 0.36, blue: 0.36, alpha: 1), ending: NSColor(red: 0.05, green: 0.16, blue: 0.2, alpha: 1))!.draw(in: p, angle: -90)
    let c = NSBezierPath(); c.lineWidth = s * 0.066; c.lineCapStyle = .round; c.lineJoinStyle = .round
    c.move(to: NSPoint(x: s * 0.31, y: s * 0.64)); c.line(to: NSPoint(x: s * 0.45, y: s * 0.5)); c.line(to: NSPoint(x: s * 0.31, y: s * 0.36)); NSColor(red: 0.95, green: 0.93, blue: 0.87, alpha: 1).setStroke(); c.stroke()
    let b = NSBezierPath(); b.lineWidth = s * 0.066; b.lineCapStyle = .round; b.move(to: NSPoint(x: s * 0.53, y: s * 0.36)); b.line(to: NSPoint(x: s * 0.69, y: s * 0.36)); NSColor(red: 1, green: 0.67, blue: 0.3, alpha: 1).setStroke(); b.stroke()
    NSGraphicsContext.restoreGraphicsState()
    try! r.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(out)/icon_\(pt)x\(pt)\(scale == 2 ? "@2x" : "").png"))
}
