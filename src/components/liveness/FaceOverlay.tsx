import React from 'react';
import { View, StyleSheet } from 'react-native';

interface Props {
  detected: boolean;
}

export default function FaceOverlay({ detected }: Props) {
  return (
    <View style={[
      styles.overlay,
      detected ? styles.detected : styles.undetected
    ]} />
  );
}

const styles = StyleSheet.create({
  overlay: {
    position: 'absolute',
    top: '20%',
    left: '10%',
    right: '10%',
    bottom: '20%',
    borderRadius: 999,
    borderWidth: 3,
  },
  detected: {
    borderColor: '#00FF00',
  },
  undetected: {
    borderColor: '#FFFFFF',
  },
});