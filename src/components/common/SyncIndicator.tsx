import React from 'react';

import {
  View,
  Text,
  StyleSheet,
} from 'react-native';

import {
  useSyncManager,
} from '../../hooks/useSyncManager';

export default function SyncIndicator() {
  const {
    isOnline,
    status,
    queueCount,
  } = useSyncManager();

  if (
    isOnline &&
    status === 'idle' &&
    queueCount === 0
  ) {
    return null;
  }

  return (
    <View
      style={[
        styles.bar,
        !isOnline &&
          styles.offline,
      ]}
    >
      <Text style={styles.text}>
        {!isOnline
          ? `Offline — ${queueCount} records queued`
          : status === 'syncing'
          ? 'Syncing...'
          : status === 'error'
          ? 'Sync failed — will retry'
          : `${queueCount} records pending sync`}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  bar: {
    backgroundColor: '#f39c12',

    padding: 8,

    alignItems: 'center',
  },

  offline: {
    backgroundColor: '#e74c3c',
  },

  text: {
    color: '#fff',

    fontSize: 12,

    fontWeight: '600',
  },
});