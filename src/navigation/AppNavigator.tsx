import React from 'react';

import {
  NavigationContainer,
} from '@react-navigation/native';

import {
  createStackNavigator,
} from '@react-navigation/stack';

import {
  RootStackParamList,
} from './types';

import SplashScreen from '../screens/SplashScreen';

import EnrollmentScreen from '../screens/EnrollmentScreen';

import AuthenticationScreen from '../screens/AuthenticationScreen';

import LivenessCheckScreen from '../screens/LivenessCheckScreen';

import SuccessScreen from '../screens/SuccessScreen';

import SyncStatusScreen from '../screens/SyncStatusScreen';

const Stack =
  createStackNavigator<RootStackParamList>();

export default function AppNavigator() {
  return (
    <NavigationContainer>
      <Stack.Navigator
        initialRouteName="Splash"
        screenOptions={{
          headerShown: false,
        }}
      >
        <Stack.Screen
          name="Splash"
          component={SplashScreen}
        />

        <Stack.Screen
          name="Authentication"
          component={
            AuthenticationScreen
          }
        />

        <Stack.Screen
          name="Enrollment"
          component={EnrollmentScreen}
        />

        <Stack.Screen
          name="Liveness"
          component={
            LivenessCheckScreen
          }
        />

        <Stack.Screen
          name="Success"
          component={SuccessScreen}
        />

        <Stack.Screen
          name="SyncStatus"
          component={
            SyncStatusScreen
          }
        />
      </Stack.Navigator>
    </NavigationContainer>
  );
}