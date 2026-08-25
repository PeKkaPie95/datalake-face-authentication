import React from 'react';

import {
  View,
  Text,
  StyleSheet,
} from 'react-native';

import {
  useCameraPermission,
} from 'react-native-vision-camera';

import Button from '../common/Button';

export default function CameraPermission() {
  const {
    requestPermission,
  } = useCameraPermission();

  return (
    <View style={styles.container}>
      <Text style={styles.title}>
        Camera Permission Required
      </Text>

      <Text style={styles.subtitle}>
        This app needs camera access
        for facial authentication.
      </Text>

      <Button
        label="Grant Permission"
        onPress={requestPermission}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,

    alignItems: 'center',

    justifyContent: 'center',

    padding: 24,
  },

  title: {
    fontSize: 20,

    fontWeight: '700',

    marginBottom: 12,

    color: '#fff',
  },

  subtitle: {
    fontSize: 14,

    color: '#aaa',

    textAlign: 'center',

    marginBottom: 24,
  },
});