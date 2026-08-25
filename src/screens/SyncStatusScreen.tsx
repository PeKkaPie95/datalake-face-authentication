import React from 'react';

import {
  View,
  Text,
  StyleSheet,
  ScrollView,
} from 'react-native';

import { useNavigation } from '@react-navigation/native';

import { NavProp } from '../navigation/types';

import { useSyncManager } from '../hooks/useSyncManager';

import Button from '../components/common/Button';

import StatusBadge from '../components/common/StatusBadge';

export default function SyncStatusScreen() {
  const nav =
    useNavigation<
      NavProp<'SyncStatus'>
    >();

  const {
    isOnline,
    status,
    queueCount,
    lastSyncAt,
    triggerSync,
    error,
  } = useSyncManager();

  return (
    <ScrollView
      style={styles.container}
      contentContainerStyle={
        styles.content
      }>
      <Text style={styles.title}>
        Sync Status
      </Text>

      <StatusBadge
        status={
          isOnline
            ? 'success'
            : 'error'
        }
        label={
          isOnline
            ? 'Online'
            : 'Offline'
        }
      />

      <View style={styles.card}>
        <Row
          label="Queue"
          value={`${queueCount} records pending`}
        />

        <Row
          label="Sync status"
          value={status}
        />

        <Row
          label="Last sync"
          value={
            lastSyncAt
              ? new Date(
                  lastSyncAt,
                ).toLocaleString()
              : 'Never'
          }
        />

        {error && (
          <Row
            label="Error"
            value={error}
            valueColor="#e74c3c"
          />
        )}
      </View>

      <Button
        label="Sync Now"
        onPress={triggerSync}
        disabled={
          !isOnline ||
          status === 'syncing'
        }
      />

      <Button
        label="Back"
        onPress={() =>
          nav.goBack()
        }
        variant="secondary"
      />
    </ScrollView>
  );
}

function Row({
  label,
  value,
  valueColor = '#fff',
}: {
  label: string;
  value: string;
  valueColor?: string;
}) {
  return (
    <View style={styles.row}>
      <Text style={styles.label}>
        {label}
      </Text>

      <Text
        style={[
          styles.value,
          { color: valueColor },
        ]}>
        {value}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0f0f0f',
  },

  content: {
    padding: 24,
  },

  title: {
    fontSize: 24,
    fontWeight: '800',
    color: '#fff',
    marginBottom: 16,
  },

  card: {
    backgroundColor: '#1e1e1e',

    borderRadius: 12,

    padding: 16,

    marginVertical: 16,
  },

  row: {
    flexDirection: 'row',
    justifyContent: 'space-between',

    paddingVertical: 10,

    borderBottomWidth: 0.5,
    borderBottomColor: '#333',
  },

  label: {
    color: '#888',
    fontSize: 14,
  },

  value: {
    color: '#fff',
    fontSize: 14,
    fontWeight: '500',
  },
});