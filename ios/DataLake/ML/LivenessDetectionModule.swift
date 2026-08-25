import Foundation

@objc(LivenessDetectionModule)
class LivenessDetectionModule: NSObject {

  private var interpreter: CoreMLInterpreter?

  @objc static func requiresMainQueueSetup() -> Bool { false }

  @objc func loadModel(
    _ resolve: @escaping RCTPromiseResolveBlock,
    reject:    @escaping RCTPromiseRejectBlock
  ) {
    do {
      interpreter = try CoreMLInterpreter(modelName: "LivenessV2")
      resolve("loaded")
    } catch {
      reject("LOAD_ERROR", error.localizedDescription, error)
    }
  }

  /// inputArray: flattened Float32 [1, 128, 128, 3], normalised to [-1, 1]
  /// Returns: NSNumber — probability that the face is REAL (0.0–1.0).
  ///          Threshold >= 0.5 → real.
  @objc func classifyLiveness(
    _ inputArray: [NSNumber],
    resolve: @escaping RCTPromiseResolveBlock,
    reject:  @escaping RCTPromiseRejectBlock
  ) {
    guard let interp = interpreter else {
      reject("NOT_LOADED", "Call loadModel first", nil); return
    }
    do {
      let floats = inputArray.map { $0.floatValue }
      let logits = try interp.run(
        inputArray: floats,
        inputShape: [1, 128, 128, 3],
        inputName:  "input",
        outputName: "output"
      )
      // Softmax over 2 classes: [spoof, real]
      let exp0     = exp(logits[0])
      let exp1     = exp(logits[1])
      let realProb = exp1 / (exp0 + exp1)
      resolve(NSNumber(value: realProb))
    } catch {
      reject("INFERENCE_ERROR", error.localizedDescription, error)
    }
  }
}