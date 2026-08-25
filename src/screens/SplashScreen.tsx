import React, { useEffect } from 'react';
import { View, Text, ActivityIndicator, StyleSheet } from 'react-native';
import { useNavigation } from '@react-navigation/native';

import { NavProp } from '../navigation/types';

import { getDatabase } from '../storage/database';

import { loadFaceModel } from '../modules/faceRecognition';

import { configureAWS } from '../config/awsConfig';

import { logger } from '../utils/logger';

export default function SplashScreen() {
  const nav = useNavigation<NavProp<'Splash'>>();

  useEffect(() => {
    (async () => {
      try {
        configureAWS();

        await getDatabase();

        await loadFaceModel();

        logger.info('App initialised');

        nav.reset({
          index: 0,
          routes: [{ name: 'Authentication' }],
        });
      } catch (e) {
        logger.error('Init failed:', e);
      }
    })();
  }, []);

  return (
    <View style={styles.container}>
      <Text style={styles.title}>
        Datalake
      </Text>

      <Text style={styles.subtitle}>
        Face Authentication
      </Text>

      <ActivityIndicator
        size="large"
        color="#1a73e8"
        style={{ marginTop: 40 }}
      />

      <Text style={styles.status}>
        Initialising...
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0f0f0f',
    alignItems: 'center',
    justifyContent: 'center',
  },

  title: {
    fontSize: 36,
    fontWeight: '800',
    color: '#fff',
    letterSpacing: 2,
  },

  subtitle: {
    fontSize: 16,
    color: '#888',
    marginTop: 8,
  },

  status: {
    color: '#555',
    fontSize: 13,
    marginTop: 16,
  },
});