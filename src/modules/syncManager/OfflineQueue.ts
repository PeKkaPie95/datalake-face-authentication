import {
  getUnsyncedAttendance,
  markAttendanceSynced,
  incrementSyncAttempt,
} from '../../storage/AttendanceStore';

import {
  uploadAttendanceBatch,
} from './AWSUploader';

import {
  purgeOldSyncedRecords,
} from './DataPurge';

import { store } from '../../store';

import {
  setSyncStatus,
  syncComplete,
  syncError,
  setQueueCount,
} from '../../store/syncSlice';

import {
  MAX_SYNC_ATTEMPTS,
} from '../../config/constants';

import { logger } from '../../utils/logger';

export async function flushQueue(): Promise<void> {
  const pending =
    await getUnsyncedAttendance();

  store.dispatch(
    setQueueCount(pending.length),
  );

  if (!pending.length) {
    return;
  }

  store.dispatch(
    setSyncStatus('syncing'),
  );

  logger.info(
    `Flushing ${pending.length} queued records...`,
  );

  const eligible = pending.filter(
    record =>
      record.syncAttempts <
      MAX_SYNC_ATTEMPTS,
  );

  if (!eligible.length) {
    store.dispatch(
      syncError(
        'Max retry attempts reached',
      ),
    );

    return;
  }

  const success =
    await uploadAttendanceBatch(
      eligible,
    );

  if (success) {
    for (const record of eligible) {
      await markAttendanceSynced(
        record.id,
      );
    }

    await purgeOldSyncedRecords();

    store.dispatch(syncComplete());
  } else {
    for (const record of eligible) {
      await incrementSyncAttempt(
        record.id,
      );
    }

    store.dispatch(
      syncError(
        'Upload failed, will retry on next connection',
      ),
    );
  }
}