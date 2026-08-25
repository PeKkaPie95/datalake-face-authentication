import { DetectedFace } from '../../types/face.types';

import { HeadPoseResult } from '../../types/liveness.types';

import {
  HEAD_TURN_THRESHOLD,
} from '../../config/constants';

export function estimateHeadPose(
  face: DetectedFace,
): HeadPoseResult {
  const yaw =
    face.headEulerAngleY ?? 0;

  const pitch =
    face.headEulerAngleX ?? 0;

  return {
    yaw,

    pitch,

    isTurnedLeft:
      yaw < -HEAD_TURN_THRESHOLD,

    isTurnedRight:
      yaw > HEAD_TURN_THRESHOLD,
  };
}