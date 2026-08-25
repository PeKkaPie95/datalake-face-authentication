import {
  createSlice,
  PayloadAction,
} from '@reduxjs/toolkit';

interface SettingsState {
  similarityThreshold: number;

  livenessEnabled: boolean;

  autoPurgeAfterDays: number;
}

const initialState: SettingsState = {
  similarityThreshold: 0.65,

  livenessEnabled: true,

  autoPurgeAfterDays: 30,
};

const settingsSlice = createSlice({
  name: 'settings',

  initialState,

  reducers: {
    setThreshold: (
      state,
      action: PayloadAction<number>,
    ) => {
      state.similarityThreshold = action.payload;
    },

    toggleLiveness: state => {
      state.livenessEnabled =
        !state.livenessEnabled;
    },

    setPurgeDays: (
      state,
      action: PayloadAction<number>,
    ) => {
      state.autoPurgeAfterDays =
        action.payload;
    },
  },
});

export const {
  setThreshold,
  toggleLiveness,
  setPurgeDays,
} = settingsSlice.actions;

export default settingsSlice.reducer;