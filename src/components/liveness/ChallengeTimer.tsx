import React, {
  useEffect,
} from 'react';

import {
  View,
  StyleSheet,
} from 'react-native';

import Animated, {
  useSharedValue,
  useAnimatedStyle,
  withTiming,
  Easing,
} from 'react-native-reanimated';

interface Props {
  durationMs: number;

  onTimeout: () => void;
}

export default function ChallengeTimer({
  durationMs,
  onTimeout,
}: Props) {
  const progress =
    useSharedValue(1);

  useEffect(() => {
    progress.value = withTiming(
      0,
      {
        duration: durationMs,

        easing: Easing.linear,
      },
    );

    const timeout = setTimeout(
      onTimeout,
      durationMs,
    );

    return () =>
      clearTimeout(timeout);
  }, []);

  const animatedStyle =
    useAnimatedStyle(() => ({
      width: `${
        progress.value * 100
      }%`,

      backgroundColor:
        progress.value > 0.4
          ? '#2ecc71'
          : '#e74c3c',
    }));

  return (
    <View style={styles.track}>
      <Animated.View
        style={[
          styles.bar,
          animatedStyle,
        ]}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  track: {
    width: '100%',

    height: 6,

    backgroundColor: '#333',

    borderRadius: 3,

    overflow: 'hidden',
  },

  bar: {
    height: '100%',

    borderRadius: 3,
  },
});