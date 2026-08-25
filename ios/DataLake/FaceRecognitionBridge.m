#import <React/RCTBridgeModule.h>

@interface RCT_EXTERN_MODULE(FaceRecognitionModule, NSObject)

RCT_EXTERN_METHOD(
  loadModel:(RCTPromiseResolveBlock)resolve
  reject:(RCTPromiseRejectBlock)reject
)

RCT_EXTERN_METHOD(
  getEmbedding:(NSArray<NSNumber *> *)inputArray
  resolve:(RCTPromiseResolveBlock)resolve
  reject:(RCTPromiseRejectBlock)reject
)

RCT_EXTERN_METHOD(
  unloadModel:(RCTPromiseResolveBlock)resolve
  reject:(RCTPromiseRejectBlock)reject
)

@end