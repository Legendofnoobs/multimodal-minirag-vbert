import Foundation
import Vision
import AppKit

let args = CommandLine.arguments
if args.count < 2 {
    fputs("Usage: mac_ocr <image_path>\n", stderr)
    exit(1)
}

let path = args[1]
guard let nsImage = NSImage(contentsOfFile: path),
      let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("Failed to load image: \(path)\n", stderr)
    exit(1)
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
    guard let results = request.results else { exit(0) }
    var lines: [String] = []
    for obs in results {
        if let top = obs.topCandidates(1).first {
            lines.append(top.string)
        }
    }
    print(lines.joined(separator: "\n"))
} catch {
    fputs("OCR error: \(error)\n", stderr)
    exit(1)
}
