import React, {
  useState,
  useCallback,
} from 'react';

import {
  View,
  Text,
  TextInput,
  StyleSheet,
  Alert,
} from 'react-native';

import { useNavigation } from '@react-navigation/native';

import { NavProp } from '../navigation/types';

import { useCamera } from '../hooks/useCamera';

import {
  detectFace,
  getEmbedding,
} from '../modules/faceRecognition';

import { averageEmbeddings } from '../utils/embeddingUtils';

import { saveEmbedding } from '../storage/FaceEmbeddingStore';

import { ENROLLMENT_FRAMES } from '../config/constants';

import CameraView from '../components/camera/CameraView';

import Button from '../components/common/Button';

export default function EnrollmentScreen() {
  const nav =
    useNavigation<
      NavProp<'Enrollment'>
    >();

  const { cameraRef, device } = useCamera();

  const [name, setName] =
    useState('');

  const [userId, setUserId] =
    useState('');

  const [loading, setLoading] =
    useState(false);

  const [
    progress,
    setProgress,
  ] = useState(0);

  const handleEnroll =
    useCallback(async () => {
      if (
        !name.trim() ||
        !userId.trim()
      ) {
        Alert.alert(
          'Missing fields',
          'Please enter both name and user ID.',
        );

        return;
      }

      if (!cameraRef.current) {
        return;
      }

      setLoading(true);

      try {
        const embeddings:
          number[][] = [];

        for (
          let i = 0;
          i < ENROLLMENT_FRAMES;
          i++
        ) {
          const photo =
            await cameraRef.current.takePhoto({
              flash: 'off',
            });

          const face =
            await detectFace(
              `file://${photo.path}`,
            );

          if (!face) {
            Alert.alert(
              'No face detected',
              'Please centre your face.',
            );

            setLoading(false);

            return;
          }

          const emb = await getEmbedding(
            `file://${photo.path}`,
            face.box,
          );

          embeddings.push(emb);

          setProgress(i + 1);

          await new Promise(r =>
            setTimeout(r, 500),
          );
        }

        const avg =
          averageEmbeddings(
            embeddings,
          );

        await saveEmbedding(
          userId.trim(),
          name.trim(),
          avg,
        );

        Alert.alert(
          'Enrolled!',
          `${name} has been enrolled successfully.`,
          [
            {
              text: 'OK',
              onPress: () =>
                nav.navigate(
                  'Authentication',
                ),
            },
          ],
        );
      } catch (e: any) {
        Alert.alert(
          'Error',
          e.message,
        );
      } finally {
        setLoading(false);

        setProgress(0);
      }
    }, [
      name,
      userId,
      nav,
    ]);

  return (
    <View style={styles.container}>
      <CameraView
        cameraRef={cameraRef}
        device={device}
        faceDetected
      />

      <View style={styles.form}>
        <Text style={styles.title}>
          New User Enrolment
        </Text>

        <TextInput
          style={styles.input}
          placeholder="Full Name"
          placeholderTextColor="#666"
          value={name}
          onChangeText={setName}
        />

        <TextInput
          style={styles.input}
          placeholder="Employee ID"
          placeholderTextColor="#666"
          value={userId}
          onChangeText={setUserId}
        />

        {loading && (
          <Text style={styles.progress}>
            Capturing frame {progress}/
            {ENROLLMENT_FRAMES}...
          </Text>
        )}

        <Button
          label="Enrol"
          onPress={handleEnroll}
          loading={loading}
        />

        <Button
          label="Back"
          onPress={() =>
            nav.goBack()
          }
          variant="secondary"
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

  form: {
    flex: 1,
    backgroundColor: '#0f0f0f',
    padding: 24,
  },

  title: {
    fontSize: 20,
    fontWeight: '700',
    color: '#fff',
    marginBottom: 16,
  },

  input: {
    backgroundColor: '#1e1e1e',
    color: '#fff',

    borderRadius: 10,

    paddingHorizontal: 14,
    paddingVertical: 12,

    marginBottom: 12,

    fontSize: 15,
  },

  progress: {
    color: '#1a73e8',
    textAlign: 'center',
    marginBottom: 8,
  },
});