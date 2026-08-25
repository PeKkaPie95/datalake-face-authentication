import {
  useRef,
  useEffect,
} from 'react';

import {
  Camera,
  useCameraDevice,
  useCameraPermission,
} from 'react-native-vision-camera';

export function useCamera() {
  const device =
    useCameraDevice('front');

  const {
    hasPermission,
    requestPermission,
  } = useCameraPermission();

  const cameraRef =
    useRef<Camera>(null);

  useEffect(() => {
    if (!hasPermission) {
      requestPermission();
    }
  }, [hasPermission]);

  return {
    device,

    hasPermission,

    cameraRef,
  };
}