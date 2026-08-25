import NetInfo from '@react-native-community/netinfo';

import { store } from '../../store';

import { setOnline } from '../../store/syncSlice';

export function startNetworkMonitor(
  onOnline: () => void,
): () => void {
  const unsubscribe =
    NetInfo.addEventListener(state => {
      const online = !!(
        state.isConnected &&
        state.isInternetReachable
      );

      store.dispatch(setOnline(online));

      if (online) {
        onOnline();
      }
    });

  return unsubscribe;
}