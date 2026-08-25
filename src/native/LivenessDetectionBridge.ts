import { NativeModules } from 'react-native';

const { LivenessDetectionModule } = NativeModules;

export async function nativeLoadLivenessModel(): Promise<void> {
  await LivenessDetectionModule.loadModel();
}

/**
 * Returns probability [0–1] that the face is real (not a spoof).
 * Threshold at >= 0.5 for REAL.
 */
export async function nativeClassifyLiveness(input: number[]): Promise<number> {
  return LivenessDetectionModule.classifyLiveness(input);
}