// SSD output decoding for the Core ML conversion of AIZOOTech FaceMaskDetection.
// Sources and license are listed in README.md.
import CoreML
import Foundation
import Vision

struct Detection: Encodable {
    let label: String
    let score: Float
    let box: [Double]
}

struct Prediction: Encodable {
    let name: String
    let hits: [Detection]
}

func iou(_ a: [Double], _ b: [Double]) -> Double {
    let w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    let h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    let total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (total - w * h)
}

let config = MLModelConfiguration()
config.computeUnits = .cpuOnly
let model = try MLModel(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]), configuration: config)
let data = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[2]))
let anchors = (try JSONSerialization.jsonObject(with: data) as! [String: [[Double]]])["anchors"]!
let request = VNCoreMLRequest(model: try VNCoreMLModel(for: model))
request.imageCropAndScaleOption = .scaleFill
let encoder = JSONEncoder()
let live = CommandLine.arguments.contains("--jpeg-pipe")

func send(_ value: Data) {
    FileHandle.standardOutput.write(value)
    FileHandle.standardOutput.write(Data([10]))
}

if live { send(Data("ready".utf8)) }

while let filename = readLine() {
    try autoreleasepool {
        let handler: VNImageRequestHandler
        let name: String
        if live {
            guard let jpeg = Data(base64Encoded: filename) else { throw CocoaError(.fileReadCorruptFile) }
            handler = VNImageRequestHandler(data: jpeg, options: [:])
            name = ""
        } else {
            let file = URL(fileURLWithPath: filename)
            handler = VNImageRequestHandler(url: file, options: [:])
            name = file.lastPathComponent
        }
        try handler.perform([request])
        let outputs = Dictionary(uniqueKeysWithValues: (request.results as! [VNCoreMLFeatureValueObservation]).map {
            ($0.featureName, $0.featureValue.multiArrayValue!)
        })
        let scores = outputs["output_scores"]!, bounds = outputs["output_bounds"]!
        precondition(scores.shape.map(\.intValue) == [1, anchors.count, 2])
        precondition(bounds.shape.map(\.intValue) == [1, anchors.count, 4])
        precondition(scores.dataType == .float32 && bounds.dataType == .float32)
        let score = scores.dataPointer.assumingMemoryBound(to: Float.self)
        let boundsArray = bounds.dataPointer.assumingMemoryBound(to: Float.self)
        let ss = scores.strides.map(\.intValue), bs = bounds.strides.map(\.intValue)
        var hits: [Detection] = []
        for i in anchors.indices {
            let mask = score[i * ss[1]], noMask = score[i * ss[1] + ss[2]]
            let confidence = max(mask, noMask)
            guard confidence > 0.8 && confidence > 5 * min(mask, noMask) else { continue }
            let anchor = anchors[i], j = i * bs[1], offset = bs[2]
            let aw = anchor[2] - anchor[0], ah = anchor[3] - anchor[1]
            let cx = anchor[0] + aw * (0.5 + 0.1 * Double(boundsArray[j]))
            let cy = anchor[1] + ah * (0.5 + 0.1 * Double(boundsArray[j + offset]))
            let w = aw * exp(0.2 * Double(boundsArray[j + 2 * offset]))
            let h = ah * exp(0.2 * Double(boundsArray[j + 3 * offset]))
            hits.append(Detection(label: mask > noMask ? "mask" : "no_mask", score: confidence,
                                  box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
        }
        var kept: [Detection] = []
        for hit in hits.sorted(by: { $0.score > $1.score }) {
            if !kept.contains(where: { iou(hit.box, $0.box) >= 0.2 }) {
                kept.append(hit)
            }
        }
        send(try encoder.encode(Prediction(name: name, hits: kept)))
    }
}
