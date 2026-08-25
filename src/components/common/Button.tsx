import React from 'react';

import {
  TouchableOpacity,
  Text,
  ActivityIndicator,
  StyleSheet,
  ViewStyle,
} from 'react-native';

interface Props {
  label: string;

  onPress: () => void;

  loading?: boolean;

  disabled?: boolean;

  style?: ViewStyle;

  variant?: 'primary' | 'secondary';
}

export default function Button({
  label,
  onPress,
  loading,
  disabled,
  style,
  variant = 'primary',
}: Props) {
  return (
    <TouchableOpacity
      onPress={onPress}
      disabled={disabled || loading}
      style={[
        styles.button,

        variant === 'secondary' &&
          styles.secondary,

        disabled && styles.disabled,

        style,
      ]}
    >
      {loading ? (
        <ActivityIndicator color="#fff" />
      ) : (
        <Text style={styles.label}>
          {label}
        </Text>
      )}
    </TouchableOpacity>
  );
}

const styles = StyleSheet.create({
  button: {
    backgroundColor: '#1a73e8',

    borderRadius: 12,

    paddingVertical: 14,

    alignItems: 'center',

    marginVertical: 8,
  },

  secondary: {
    backgroundColor: '#444',
  },

  disabled: {
    opacity: 0.5,
  },

  label: {
    color: '#fff',

    fontSize: 16,

    fontWeight: '600',
  },
});