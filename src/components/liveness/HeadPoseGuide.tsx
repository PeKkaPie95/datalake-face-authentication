import React from 'react';

import {
  View,
  Text,
  StyleSheet,
} from 'react-native';

import {
  ChallengeType,
} from '../../types/liveness.types';

export default function HeadPoseGuide({
  challenge,
}: {
  challenge: ChallengeType;
}) {
  if (
    challenge !== 'turn_left' &&
    challenge !== 'turn_right'
  ) {
    return null;
  }

  return (
    <View style={styles.container}>
      <Text style={styles.arrow}>
        {challenge === 'turn_left'
          ? '← ← ←'
          : '→ → →'}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    alignItems: 'center',

    marginTop: 8,
  },

  arrow: {
    color: '#fff',

    fontSize: 24,

    fontWeight: '700',

    letterSpacing: 4,
  },
});