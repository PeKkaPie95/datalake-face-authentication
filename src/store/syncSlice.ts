import {
  createSlice,
  PayloadAction,
} from '@reduxjs/toolkit';

import { SyncStatus } from '../types/sync.types';

interface SyncState {
  status: SyncStatus;

  queueCount: number;

  lastSyncAt: number | null;

  error: string | null;

  isOnline: boolean;
}

const initialState: SyncState = {
  status: 'idle',

  queueCount: 0,

  lastSyncAt: null,

  error: null,

  isOnline: false,
};

const syncSlice = createSlice({
  name: 'sync',

  initialState,

  reducers: {
    setOnline: (
      state,
      action: PayloadAction<boolean>,
    ) => {
      state.isOnline = action.payload;
    },

    setSyncStatus: (
      state,
      action: PayloadAction<SyncStatus>,
    ) => {
      state.status = action.payload;
    },

    setQueueCount: (
      state,
      action: PayloadAction<number>,
    ) => {
      state.queueCount = action.payload;
    },

    syncComplete: state => {
      state.status = 'success';

      state.lastSyncAt = Date.now();

      state.queueCount = 0;
    },

    syncError: (
      state,
      action: PayloadAction<string>,
    ) => {
      state.status = 'error';

      state.error = action.payload;
    },
  },
});

export const {
  setOnline,
  setSyncStatus,
  setQueueCount,
  syncComplete,
  syncError,
} = syncSlice.actions;

export default syncSlice.reducer;