import { VisionCameraProxy, Frame } from 'react-native-vision-camera';
import { preprocessFaceRGBA } from '../../utils/imagePreprocessing';
import { nativeGetEmbedding }  from '../../native/FaceRecognitionBridge';

const plugin = VisionCameraProxy.initFrameProcessorPlugin('faceEmbedPlugin', {});

/**
 * Extracts a real RGBA buffer from a VisionCamera Frame,
 * crops to the face box, preprocesses, and runs TFLite inference.
 *
 * Usage inside a useFrameProcessor() worklet:
 *   const embedding = await runOnJS(getFrameEmbedding)(frame, faceBox);
 */
export async function getFrameEmbedding(
  frame: Frame,
  faceBox: { x: number; y: number; width: number; height: number },
): Promise<number[]> {
  // Get raw RGBA bytes from the frame via the native plugin
  const rgba = plugin?.call(frame, {}) as Uint8Array | null;

  if (!rgba) {
    throw new Error('Frame processor plugin returned null — check native setup');
  }

  const tensor    = preprocessFaceRGBA(rgba, frame.width, frame.height, faceBox);
  const embedding = await nativeGetEmbedding(Array.from(tensor));
  return embedding;
}