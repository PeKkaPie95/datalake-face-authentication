import FaceDetection from '@react-native-ml-kit/face-detection';

import { DetectedFace } from '../../types/face.types';

const detector = FaceDetection.onDeviceDetector({
  performanceMode: 'fast',

  landmarkMode: 'all',

  contourMode: 'all',

  classificationMode: 'all',

  minFaceSize: 0.15,
});

export async function detectFace(
  imageUri: string,
): Promise<DetectedFace | null> {
  const faces = await detector.processImage(imageUri);

  if (!faces.length) {
    return null;
  }

  // Return the largest face by area
  const face = faces.reduce((best, current) =>
    current.frame.width * current.frame.height >
    best.frame.width * best.frame.height
      ? current
      : best,
  );

  return {
    box: {
      x: face.frame.left,

      y: face.frame.top,

      width: face.frame.width,

      height: face.frame.height,
    },

    landmarks: (face.landmarks ?? []).map(
      landmark => ({
        x: landmark.x,
        y: landmark.y,
      }),
    ),

    headEulerAngleY:
      face.headEulerAngleY ?? 0,

    headEulerAngleX:
      face.headEulerAngleX ?? 0,

    leftEyeOpenProbability:
      face.leftEyeOpenProbability ?? 1,

    rightEyeOpenProbability:
      face.rightEyeOpenProbability ?? 1,

    smilingProbability:
      face.smilingProbability ?? 0,
  };
}