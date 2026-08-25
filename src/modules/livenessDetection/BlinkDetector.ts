import {
  DetectedFace,
  FaceLandmark,
} from '../../types/face.types';

import { EARResult } from '../../types/liveness.types';

import {
  EAR_BLINK_THRESHOLD,
} from '../../config/constants';

// ML Kit left/right eye contour landmark indices
const LEFT_EYE_INDICES = [0, 1, 2, 3, 4, 5];

const RIGHT_EYE_INDICES = [0, 1, 2, 3, 4, 5];

function eyeAspectRatio(
  landmarks: FaceLandmark[],
): number {
  if (landmarks.length < 6) {
    return 1.0;
  }

  const [
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
  ] = landmarks;

  const A = dist(p2, p6);

  const B = dist(p3, p5);

  const C = dist(p1, p4);

  return (A + B) / (2.0 * C + 1e-7);
}

function dist(
  a: FaceLandmark,
  b: FaceLandmark,
): number {
  return Math.sqrt(
    (a.x - b.x) ** 2 +
      (a.y - b.y) ** 2,
  );
}

export function detectBlink(
  face: DetectedFace,
): EARResult {
  // ML Kit directly provides eye openness probabilities
  const leftOpen =
    face.leftEyeOpenProbability;

  const rightOpen =
    face.rightEyeOpenProbability;

  const avg =
    (leftOpen + rightOpen) / 2;

  const isBlinking =
    avg < EAR_BLINK_THRESHOLD;

  return {
    left: leftOpen,

    right: rightOpen,

    avg,

    isBlinking,
  };
}