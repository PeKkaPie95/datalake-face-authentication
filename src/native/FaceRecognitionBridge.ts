import { NativeModules, Platform } from 'react-native';

const { FaceRecognitionModule } = NativeModules;

if (!FaceRecognitionModule) {
  console.warn(
    'FaceRecognitionModule native module not found. ' +
    'Make sure FaceRecognitionPackage is registered in MainApplication.java ' +
    'and pod install has been run for iOS.'
  );
}

export async function nativeLoadFaceModel(): Promise<void> {
  await FaceRecognitionModule.loadModel();
}

export async function nativeGetEmbedding(input: number[]): Promise<number[]> {
  return FaceRecognitionModule.getEmbedding(input);
}

export async function nativeUnloadFaceModel(): Promise<void> {
  await FaceRecognitionModule.unloadModel();
}