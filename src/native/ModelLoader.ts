import { nativeLoadFaceModel }      from './FaceRecognitionBridge';
import { nativeLoadLivenessModel }  from './LivenessDetectionBridge';
import { logger } from '../utils/logger';

let modelsLoaded = false;

export async function loadAllModels(): Promise<void> {
  if (modelsLoaded) return;
  try {
    await Promise.all([
      nativeLoadFaceModel(),
      nativeLoadLivenessModel(),
    ]);
    modelsLoaded = true;
    logger.info('All native models loaded');
  } catch (e) {
    logger.error('Model load failed:', e);
    throw e;
  }
}

export function areModelsLoaded(): boolean {
  return modelsLoaded;
}