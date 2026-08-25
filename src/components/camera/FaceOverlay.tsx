import React from 'react';

import {
  View,
  StyleSheet,
  Dimensions,
} from 'react-native';

import Animated, {
  useAnimatedStyle,
  useSharedValue,
  withRepeat,
  withTiming,
} from 'react-native-reanimated';

const { width } =
  Dimensions.get('window');

const OVAL_WIDTH = width * 0.65;

const OVAL_HEIGHT =
  OVAL_WIDTH * 1.3;

export default function FaceOverlay({
  detected,
}: {
  detected: boolean;
}) {
  const opacity =
    useSharedValue(0.4);

  React.useEffect(() => {
    opacity.value = withRepeat(
      withTiming(
        detected ? 1 : 0.4,
        {
          duration: 600,
        },
      ),
      -1,
      true,
    );
  }, [detected]);

  const animatedStyle =
    useAnimatedStyle(() => ({
      borderColor: detected
        ? `rgba(46,204,113,${opacity.value})`
        : `rgba(255,255,255,${opacity.value})`,
    }));

  return (
    <View
      style={StyleSheet.absoluteFill}
      pointerEvents="none"
    >
      <View style={styles.mask}>
        <Animated.View
          style={[
            styles.oval,
            animatedStyle,
          ]}
        />
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  mask: {
    flex: 1,

    alignItems: 'center',

    justifyContent: 'center',
  },

  oval: {
    width: OVAL_WIDTH,

    height: OVAL_HEIGHT,

    borderRadius:
      OVAL_WIDTH / 2,

    borderWidth: 3,

    borderColor: 'white',
  },
});