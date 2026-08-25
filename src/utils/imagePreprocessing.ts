import {
  FACE_INPUT_SIZE,
  LIVENESS_INPUT_SIZE,
} from '../config/constants';

/** Convert raw RGBA pixel buffer to normalised Float32Array for TFLite. */
export function preprocessFaceRGBA(
  rgba: Uint8Array,
  srcWidth: number,
  srcHeight: number,
  cropBox: {
    x: number;
    y: number;
    width: number;
    height: number;
  },
): Float32Array {
  const size = FACE_INPUT_SIZE;

  const output = new Float32Array(size * size * 3);

  const {
    x: bx,
    y: by,
    width: bw,
    height: bh,
  } = cropBox;

  let idx = 0;

  for (let row = 0; row < size; row++) {
    for (let col = 0; col < size; col++) {
      const srcX = Math.floor(
        bx + (col / size) * bw,
      );

      const srcY = Math.floor(
        by + (row / size) * bh,
      );

      const px =
        (
          Math.min(srcY, srcHeight - 1) *
            srcWidth +
          Math.min(srcX, srcWidth - 1)
        ) * 4;

      // Normalize to [-1, 1]
      output[idx++] =
        rgba[px] / 127.5 - 1.0;

      output[idx++] =
        rgba[px + 1] / 127.5 - 1.0;

      output[idx++] =
        rgba[px + 2] / 127.5 - 1.0;
    }
  }

  return output;
}

export function preprocessLivenessRGBA(
  rgba: Uint8Array,
  srcWidth: number,
  srcHeight: number,
  cropBox: {
    x: number;
    y: number;
    width: number;
    height: number;
  },
): Float32Array {
  const size = LIVENESS_INPUT_SIZE;

  const output = new Float32Array(size * size * 3);

  const {
    x: bx,
    y: by,
    width: bw,
    height: bh,
  } = cropBox;

  let idx = 0;

  for (let row = 0; row < size; row++) {
    for (let col = 0; col < size; col++) {
      const srcX = Math.floor(
        bx + (col / size) * bw,
      );

      const srcY = Math.floor(
        by + (row / size) * bh,
      );

      const px =
        (
          Math.min(srcY, srcHeight - 1) *
            srcWidth +
          Math.min(srcX, srcWidth - 1)
        ) * 4;

      output[idx++] =
        rgba[px] / 127.5 - 1.0;

      output[idx++] =
        rgba[px + 1] / 127.5 - 1.0;

      output[idx++] =
        rgba[px + 2] / 127.5 - 1.0;
    }
  }

  return output;
}