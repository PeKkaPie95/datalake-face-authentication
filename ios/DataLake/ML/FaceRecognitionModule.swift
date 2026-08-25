import Foundation

@objc(FaceRecognitionModule)
class FaceRecognitionModule: NSObject {

  private var interpreter: CoreMLInterpreter?
  private let EMBEDDING_SIZE = 512

  @objc static func requiresMainQueueSetup() -> Bool { false }

  @objc func loadModel(
    _ resolve: @escaping RCTPromiseResolveBlock,
    reject:    @escaping RCTPromiseRejectBlock
  ) {
    do {
      interpreter = try CoreMLInterpreter(modelName: "MobileFaceNet")
      resolve("loaded")
    } catch {
      reject("LOAD_ERROR", error.localizedDescription, error)
    }
  }

  /// inputArray: flattened Float32 array of shape [1, 112, 112, 3], normalised to [-1, 1]
  /// Returns: [Float] of length 512 (L2-normalised embedding)
  @objc func getEmbedding(
    _ inputArray: [NSNumber],
    resolve: @escaping RCTPromiseResolveBlock,
    reject:  @escaping RCTPromiseRejectBlock
  ) {
    guard let interp = interpreter else {
      reject("NOT_LOADED", "Call loadModel first", nil); return
    }
    do {
      let floats = inputArray.map { $0.floatValue }
      let output = try interp.run(
        inputArray: floats,
        inputShape: [1, 112, 112, 3],
        inputName:  "input",
        outputName: "output"
      )
      // L2 normalise
      let norm   = sqrt(output.reduce(0) { $0 + $1 * $1 }) + 1e-7
      let normed = output.map { $0 / norm }
      resolve(normed.map { NSNumber(value: $0) })
    } catch {
      reject("INFERENCE_ERROR", error.localizedDescription, error)
    }
  }

  @objc func unloadModel(
    _ resolve: @escaping RCTPromiseResolveBlock,
    reject:    @escaping RCTPromiseRejectBlock
  ) {
    interpreter = nil
    resolve("unloaded")
  }
}