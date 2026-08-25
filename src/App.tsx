import React, { useEffect, useRef } from 'react';
import { Provider } from 'react-redux';
import { PersistGate } from 'redux-persist/integration/react';
import { GestureHandlerRootView } from 'react-native-gesture-handler';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { store, persistor } from './store';
import AppNavigator from './navigation/AppNavigator';
import { configureAWS } from './config/awsConfig';
import { startNetworkMonitor } from './modules/syncManager/NetworkMonitor';
import { flushQueue } from './modules/syncManager/OfflineQueue';

// Configure Amplify once at module load time
configureAWS();

export default function App() {
  const unsubscribeRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    // Start network monitor — flushes queue whenever connectivity is restored
    unsubscribeRef.current = startNetworkMonitor(() => {
      flushQueue();
    });

    return () => {
      if (unsubscribeRef.current) {
        unsubscribeRef.current();
      }
    };
  }, []);

  return (
    <GestureHandlerRootView style={{ flex: 1 }}>
      <SafeAreaProvider>
        <Provider store={store}>
          <PersistGate loading={null} persistor={persistor}>
            <AppNavigator />
          </PersistGate>
        </Provider>
      </SafeAreaProvider>
    </GestureHandlerRootView>
  );
}