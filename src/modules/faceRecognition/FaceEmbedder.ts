import { NativeModules } from 'react-native';
import { FaceBox } from '../../types/face.types';
import { logger } from '../../utils/logger';

const { FaceRecognition } = NativeModules;

export async function loadFaceModel(): Promise<void> {
  await FaceRecognition.loadModel();
  logger.info('FaceRecognition native model loaded');
}

export async function getEmbedding(
  imageUri: string,
  box: FaceBox,
): Promise<number[]> {
  const embedding: number[] = await FaceRecognition.getEmbedding(
    imageUri,
    box.x,
    box.y,
    box.width,
    box.height,
  );
  return embedding; // already L2-normalized on native side
}

export async function unloadFaceModel(): Promise<void> {
  await FaceRecognition.unloadModel();
}