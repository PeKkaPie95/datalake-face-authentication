#import <React/RCTBridgeModule.h>

@interface RCT_EXTERN_MODULE(LivenessDetectionModule, NSObject)

RCT_EXTERN_METHOD(
  loadModel:(RCTPromiseResolveBlock)resolve
  reject:(RCTPromiseRejectBlock)reject
)

RCT_EXTERN_METHOD(
  classifyLiveness:(NSArray<NSNumber *> *)inputArray
  resolve:(RCTPromiseResolveBlock)resolve
  reject:(RCTPromiseRejectBlock)reject
)

@end