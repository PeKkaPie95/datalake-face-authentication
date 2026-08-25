import { DetectedFace } from '../../types/face.types';

/** Add margin around detected face box for better embedding quality. */
export function expandBox(
  face: DetectedFace,

  frameWidth: number,

  frameHeight: number,

  margin = 0.2,
) {
  const {
    x,
    y,
    width,
    height,
  } = face.box;

  const marginX = width * margin;

  const marginY = height * margin;

  return {
    x: Math.max(0, x - marginX),

    y: Math.max(0, y - marginY),

    width: Math.min(
      frameWidth - x,
      width + marginX * 2,
    ),

    height: Math.min(
      frameHeight - y,
      height + marginY * 2,
    ),
  };
}