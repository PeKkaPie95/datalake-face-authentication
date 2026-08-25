import React from 'react';

import {
  View,
  Text,
  StyleSheet,
} from 'react-native';

import {
  useNavigation,
  useRoute,
  RouteProp,
} from '@react-navigation/native';

import {
  RootStackParamList,
  NavProp,
} from '../navigation/types';

import Button from '../components/common/Button';

type Route =
  RouteProp<
    RootStackParamList,
    'Success'
  >;

export default function SuccessScreen() {
  const nav =
    useNavigation<
      NavProp<'Success'>
    >();

  const route =
    useRoute<Route>();

  const {
    userName,
    similarity,
  } = route.params;

  return (
    <View style={styles.container}>
      <Text style={styles.icon}>
        ✅
      </Text>

      <Text style={styles.title}>
        Authenticated
      </Text>

      <Text style={styles.name}>
        {userName}
      </Text>

      <Text style={styles.sim}>
        Confidence:{' '}
        {(similarity * 100).toFixed(1)}%
      </Text>

      <Text style={styles.time}>
        {new Date().toLocaleTimeString()}
      </Text>

      <Button
        label="Done"
        onPress={() =>
          nav.navigate(
            'Authentication',
          )
        }
        style={styles.btn}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0f0f0f',

    alignItems: 'center',
    justifyContent: 'center',

    padding: 32,
  },

  icon: {
    fontSize: 64,
    marginBottom: 16,
  },

  title: {
    fontSize: 28,
    fontWeight: '800',
    color: '#2ecc71',
    marginBottom: 8,
  },

  name: {
    fontSize: 22,
    fontWeight: '600',
    color: '#fff',
    marginBottom: 4,
  },

  sim: {
    fontSize: 14,
    color: '#aaa',
    marginBottom: 4,
  },

  time: {
    fontSize: 13,
    color: '#555',
    marginBottom: 32,
  },

  btn: {
    width: '100%',
  },
});