import { useEffect } from 'react';

import { useSelector } from 'react-redux';

import { RootState } from '../store';

import {
  startNetworkMonitor,
} from '../modules/syncManager/NetworkMonitor';

import {
  flushQueue,
} from '../modules/syncManager/OfflineQueue';

export function useNetworkStatus() {
  const isOnline = useSelector(
    (state: RootState) =>
      state.sync.isOnline,
  );

  useEffect(() => {
    const unsubscribe =
      startNetworkMonitor(() => {
        flushQueue();
      });

    return unsubscribe;
  }, []);

  return isOnline;
}