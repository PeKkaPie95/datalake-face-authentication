export type SyncStatus = 'idle' | 'syncing' | 'success' | 'error';

export interface AttendanceRecord {
  id: string;
  userId: string;
  userName: string;
  timestamp: number;
  livenessChallenge: string;
  similarity: number;
  synced: boolean;
  syncAttempts: number;
}

export interface SyncQueueItem {
  id: string;
  type: 'attendance' | 'enrollment';
  payload: string;
  createdAt: number;
  attempts: number;
}