import { NativeModules } from 'react-native';
import { logger } from '../../utils/logger';
import { FaceBox } from '../../types/face.types';

const { LivenessDetection } = NativeModules;

export interface PassiveLivenessResult {
  isLive: boolean;
  confidence: number;
}

export async function loadLivenessModel(): Promise<void> {
  await LivenessDetection.loadModel();
  logger.info('LivenessDetection native model loaded');
}

export async function classifyLiveness(
  imageUri: string,
  box: FaceBox,
): Promise<PassiveLivenessResult> {
  return LivenessDetection.classifyLiveness(
    imageUri,
    box.x,
    box.y,
    box.width,
    box.height,
  );
}

export async function unloadLivenessModel(): Promise<void> {
  await LivenessDetection.unloadModel();
}