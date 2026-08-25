import React, {
  useState,
  useCallback,
} from 'react';

import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
} from 'react-native';

import { useNavigation } from '@react-navigation/native';

import { NavProp } from '../navigation/types';

import { useCamera } from '../hooks/useCamera';

import { useFaceRecognition } from '../hooks/useFaceRecognition';

import { useNetworkStatus } from '../hooks/useNetworkStatus';

import CameraView from '../components/camera/CameraView';

import SyncIndicator from '../components/common/SyncIndicator';

import Button from '../components/common/Button';

export default function AuthenticationScreen() {
  const nav = useNavigation<NavProp<'Authentication'>>();

  const { cameraRef, device } = useCamera();

  const {
    authenticate,
    isProcessing,
    error,
  } = useFaceRecognition();

  const [
    faceDetected,
    setFaceDetected,
  ] = useState(false);

  useNetworkStatus();

  const handleCapture = useCallback(async () => {
    if (!cameraRef.current) {
      return;
    }

    const photo = await cameraRef.current.takePhoto({
      flash: 'off',
    });

    const result = await authenticate(
      `file://${photo.path}`,
    );

    if (!result) {
      return;
    }

    if (result.matched) {
      nav.navigate('Liveness', {
        userId: result.userId!,
        userName: result.userName!,
      });
    }
  }, [authenticate, nav]);

  return (
    <View style={styles.container}>
      <SyncIndicator />

      <CameraView
        cameraRef={cameraRef}
        device={device}
        faceDetected
      />

      <View style={styles.bottom}>
        <Text style={styles.title}>
          Face Authentication
        </Text>

        {error && (
          <Text style={styles.error}>
            {error}
          </Text>
        )}

        <Button
          label={
            isProcessing
              ? 'Scanning...'
              : 'Scan Face'
          }
          onPress={handleCapture}
          loading={isProcessing}
          style={styles.btn}
        />

        <TouchableOpacity
          onPress={() =>
            nav.navigate('Enrollment')
          }>
          <Text style={styles.link}>
            New user? Enrol here
          </Text>
        </TouchableOpacity>

        <TouchableOpacity
          onPress={() =>
            nav.navigate('SyncStatus')
          }>
          <Text style={styles.link}>
            Sync status
          </Text>
        </TouchableOpacity>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#000',
  },

  bottom: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,

    padding: 24,

    backgroundColor: 'rgba(0,0,0,0.7)',
  },

  title: {
    color: '#fff',
    fontSize: 20,
    fontWeight: '700',
    textAlign: 'center',
    marginBottom: 12,
  },

  error: {
    color: '#e74c3c',
    textAlign: 'center',
    marginBottom: 8,
  },

  btn: {
    marginTop: 8,
  },

  link: {
    color: '#1a73e8',
    textAlign: 'center',
    marginTop: 12,
    fontSize: 14,
  },
});