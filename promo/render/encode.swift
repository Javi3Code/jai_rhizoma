// Encode a PNG frame sequence to a silent H.264 MP4 with AVAssetWriter.
//   swift encode.swift <framesDir> <fps> <out.mp4> <width> <height> [bitrate]
import Foundation
import AVFoundation
import CoreVideo
import ImageIO
import CoreGraphics

let a = CommandLine.arguments
guard a.count >= 6 else {
    print("usage: encode <framesDir> <fps> <out.mp4> <width> <height> [bitrate]")
    exit(1)
}
let framesDir = a[1]
let fps = Int(a[2])!
let outPath = a[3]
let width = Int(a[4])!
let height = Int(a[5])!
let bitrate = a.count > 6 ? Int(a[6])! : 8_000_000

let fm = FileManager.default
let frames = (try fm.contentsOfDirectory(atPath: framesDir))
    .filter { $0.hasSuffix(".png") }
    .sorted()
guard !frames.isEmpty else { print("no frames in \(framesDir)"); exit(1) }

try? fm.removeItem(atPath: outPath)
let url = URL(fileURLWithPath: outPath)
let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
let settings: [String: Any] = [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: width,
    AVVideoHeightKey: height,
    AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: bitrate,
        AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
        AVVideoMaxKeyFrameIntervalKey: 60,
        AVVideoExpectedSourceFrameRateKey: fps
    ]
]
let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
input.expectsMediaDataInRealTime = false
let attrs: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    kCVPixelBufferWidthKey as String: width,
    kCVPixelBufferHeightKey as String: height,
    kCVPixelBufferCGImageCompatibilityKey as String: true,
    kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
]
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: attrs)
writer.add(input)
guard writer.startWriting() else {
    print("startWriting failed: \(String(describing: writer.error))"); exit(1)
}
writer.startSession(atSourceTime: .zero)
guard let pool = adaptor.pixelBufferPool else { print("no pixel buffer pool"); exit(1) }

let space = CGColorSpaceCreateDeviceRGB()
let bmpInfo = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue

for (i, f) in frames.enumerated() {
    let path = (framesDir as NSString).appendingPathComponent(f)
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        print("bad frame \(f)"); exit(1)
    }
    while !input.isReadyForMoreMediaData { usleep(2000) }
    var pb: CVPixelBuffer?
    guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pb) == kCVReturnSuccess, let buffer = pb else {
        print("no pixel buffer at \(i)"); exit(1)
    }
    CVPixelBufferLockBaseAddress(buffer, [])
    if let ctx = CGContext(data: CVPixelBufferGetBaseAddress(buffer), width: width, height: height,
                           bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                           space: space, bitmapInfo: bmpInfo) {
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
    }
    CVPixelBufferUnlockBaseAddress(buffer, [])
    if !adaptor.append(buffer, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: CMTimeScale(fps))) {
        print("append failed at \(i): \(String(describing: writer.error))"); exit(1)
    }
}
input.markAsFinished()
let sem = DispatchSemaphore(value: 0)
writer.finishWriting { sem.signal() }
sem.wait()
if writer.status == .completed {
    print("OK \(outPath) frames=\(frames.count) fps=\(fps) \(width)x\(height)")
} else {
    print("FAILED: \(String(describing: writer.error))"); exit(1)
}
