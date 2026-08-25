import React from 'react';

import {
  StyleSheet,
  View,
} from 'react-native';

import {
  Camera,
} from 'react-native-vision-camera';

import FaceOverlay from './FaceOverlay';

interface Props {
  cameraRef: React.RefObject<Camera>;
  device: any;
  isActive?: boolean;
  faceDetected?: boolean;
}

export default function CameraView({
  cameraRef,
  device,
  isActive = true,
  faceDetected = false,
}: Props) {

  if (!device) {
    return null;
  }

  return (
    <View style={styles.container}>

      <Camera
        ref={cameraRef}
        style={StyleSheet.absoluteFill}
        device={device}
        isActive={isActive}
        photo={true}
      />

      <FaceOverlay
        detected={faceDetected}
      />

    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#000',
  },
});