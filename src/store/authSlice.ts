import {
  createSlice,
  PayloadAction,
} from '@reduxjs/toolkit';

import { MatchResult } from '../types/face.types';

interface AuthState {
  isAuthenticated: boolean;

  currentUser: {
    userId: string;
    userName: string;
  } | null;

  lastAuthAt: number | null;

  isLoading: boolean;

  error: string | null;
}

const initialState: AuthState = {
  isAuthenticated: false,

  currentUser: null,

  lastAuthAt: null,

  isLoading: false,

  error: null,
};

const authSlice = createSlice({
  name: 'auth',

  initialState,

  reducers: {
    authStart: state => {
      state.isLoading = true;
      state.error = null;
    },

    authSuccess: (
      state,
      action: PayloadAction<MatchResult>,
    ) => {
      state.isLoading = false;

      state.isAuthenticated = true;

      state.currentUser = {
        userId: action.payload.userId!,
        userName: action.payload.userName!,
      };

      state.lastAuthAt = Date.now();
    },

    authFailed: (
      state,
      action: PayloadAction<string>,
    ) => {
      state.isLoading = false;

      state.error = action.payload;
    },

    logout: state => {
      state.isAuthenticated = false;
      state.currentUser = null;
    },
  },
});

export const {
  authStart,
  authSuccess,
  authFailed,
  logout,
} = authSlice.actions;

export default authSlice.reducer;