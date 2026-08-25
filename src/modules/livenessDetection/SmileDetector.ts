import { DetectedFace } from '../../types/face.types';

import {
  MAR_SMILE_THRESHOLD,
} from '../../config/constants';

export function detectSmile(
  face: DetectedFace,
): boolean {
  return (
    (face.smilingProbability ?? 0) >=
    MAR_SMILE_THRESHOLD
  );
}