import React from 'react';

import {
  View,
  Text,
  StyleSheet,
} from 'react-native';

type Status =
  | 'success'
  | 'error'
  | 'warning'
  | 'info';

interface Props {
  status: Status;

  label: string;
}

export default function StatusBadge({
  status,
  label,
}: Props) {
  const colors: Record<
    Status,
    string
  > = {
    success: '#2ecc71',

    error: '#e74c3c',

    warning: '#f39c12',

    info: '#3498db',
  };

  return (
    <View
      style={[
        styles.badge,
        {
          backgroundColor:
            colors[status] + '22',

          borderColor:
            colors[status],
        },
      ]}
    >
      <Text
        style={[
          styles.text,
          {
            color: colors[status],
          },
        ]}
      >
        {label}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  badge: {
    borderRadius: 8,

    borderWidth: 1,

    paddingHorizontal: 10,

    paddingVertical: 4,

    alignSelf: 'center',
  },

  text: {
    fontSize: 13,

    fontWeight: '600',
  },
});