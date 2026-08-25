import { Platform } from 'react-native';

export const FACE_MODEL_PATH = Platform.select({
  android: 'mobilefacenet_int8.tflite',
  ios: 'MobileFaceNet.mlpackage',
})!;

export const LIVENESS_MODEL_PATH = Platform.select({
  android: 'liveness_v2_int8.tflite',
  ios: 'LivenessV2.mlpackage',
})!;

export const FACE_MODEL_INPUT_MEAN = 127.5;

export const FACE_MODEL_INPUT_STD = 127.5;

export const FACE_EMBEDDING_SIZE = 512;

export const LIVENESS_NUM_CLASSES = 2;