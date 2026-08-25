import { useSelector } from 'react-redux';

import { RootState } from '../store';

import {
  flushQueue,
} from '../modules/syncManager/OfflineQueue';

export function useSyncManager() {
  const sync = useSelector(
    (state: RootState) => state.sync,
  );

  return {
    ...sync,

    triggerSync: flushQueue,
  };
}