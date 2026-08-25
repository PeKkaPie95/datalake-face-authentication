import Foundation
import CoreML

/// Generic CoreML interpreter — handles loading, input prep, and output extraction.
/// Both FaceRecognitionModule and LivenessDetectionModule use this internally.
class CoreMLInterpreter {
  private let model: MLModel

  init(modelName: String) throws {
    guard let url = Bundle.main.url(
      forResource: modelName,
      withExtension: "mlpackage"
    ) else {
      throw NSError(
        domain: "CoreMLInterpreter",
        code: -1,
        userInfo: [NSLocalizedDescriptionKey: "Model file not found: \(modelName).mlpackage"]
      )
    }
    let compiled = try MLModel.compileModel(at: url)
    self.model   = try MLModel(contentsOf: compiled)
  }

  /// Run inference. inputName/outputName must match what coremltools exported.
  func run(
    inputArray: [Float],
    inputShape: [NSNumber],
    inputName:  String,
    outputName: String
  ) throws -> [Float] {
    let multiArray = try MLMultiArray(shape: inputShape, dataType: .float32)
    for (i, val) in inputArray.enumerated() {
      multiArray[i] = NSNumber(value: val)
    }
    let provider = try MLDictionaryFeatureProvider(
      dictionary: [inputName: MLFeatureValue(multiArray: multiArray)]
    )
    let result = try model.prediction(from: provider)
    guard let output = result.featureValue(for: outputName)?.multiArrayValue else {
      throw NSError(
        domain: "CoreMLInterpreter",
        code: -2,
        userInfo: [NSLocalizedDescriptionKey: "Output '\(outputName)' not found"]
      )
    }
    return (0 ..< output.count).map { output[$0].floatValue }
  }
}