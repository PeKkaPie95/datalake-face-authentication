import React, {
  useEffect,
  useRef,
} from 'react';

import {
  View,
  StyleSheet,
} from 'react-native';

import {
  useNavigation,
  useRoute,
  RouteProp,
} from '@react-navigation/native';

import {
  RootStackParamList,
  NavProp,
} from '../navigation/types';

import { useCamera } from '../hooks/useCamera';

import { useLivenessDetection } from '../hooks/useLivenessDetection';

import { logAttendance } from '../storage/AttendanceStore';

import CameraView from '../components/camera/CameraView';

import LivenessPrompt from '../components/liveness/LivenessPrompt';

import ChallengeTimer from '../components/liveness/ChallengeTimer';

import HeadPoseGuide from '../components/liveness/HeadPoseGuide';

type Route =
  RouteProp<
    RootStackParamList,
    'Liveness'
  >;

export default function LivenessCheckScreen() {
  const nav =
    useNavigation<
      NavProp<'Liveness'>
    >();

  const route =
    useRoute<Route>();

  const {
    userId,
    userName,
  } = route.params;

  const { cameraRef, device } = useCamera();

  const {
    challenge,
    result,
    startChallenge,
    checkFrame,
  } = useLivenessDetection();

  const intervalRef =
    useRef<NodeJS.Timeout | null>(
      null,
    );

  useEffect(() => {
    startChallenge();
  }, []);

  useEffect(() => {
    if (!challenge) {
      return;
    }

    intervalRef.current = setInterval(
      async () => {
        if (!cameraRef.current) {
          return;
        }

        const photo =
          await cameraRef.current.takePhoto({
            flash: 'off',
          });

        await checkFrame(
          `file://${photo.path}`,
        );
      },
      300,
    );

    return () => {
      if (intervalRef.current) {
        clearInterval(
          intervalRef.current,
        );
      }
    };
  }, [challenge]);

  useEffect(() => {
    if (result?.passed) {
      if (intervalRef.current) {
        clearInterval(
          intervalRef.current,
        );
      }

      logAttendance({
        id: Date.now().toString(),

        userId,

        userName,

        timestamp: Date.now(),

        livenessChallenge:
          result.challenge,

        similarity: 0.85,
      });

      nav.navigate('Success', {
        userName,
        similarity: 0.85,
      });
    }
  }, [result]);

  if (!challenge) {
    return null;
  }

  return (
    <View style={styles.container}>
      <CameraView
        cameraRef={cameraRef}
        device={device}
        faceDetected
      />

      <View style={styles.top}>
        <ChallengeTimer
          durationMs={
            challenge.timeoutMs
          }
          onTimeout={() =>
            nav.goBack()
          }
        />
      </View>

      <View style={styles.bottom}>
        <LivenessPrompt
          type={challenge.type}
          instruction={
            challenge.instruction
          }
        />

        <HeadPoseGuide
          challenge={
            challenge.type
          }
        />
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#000',
  },

  top: {
    position: 'absolute',
    top: 48,
    left: 24,
    right: 24,
  },

  bottom: {
    position: 'absolute',
    bottom: 48,
    left: 24,
    right: 24,
  },
});