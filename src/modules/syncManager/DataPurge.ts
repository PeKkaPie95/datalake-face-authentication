import {
  purgeAttendance,
} from '../../storage/AttendanceStore';

import { logger } from '../../utils/logger';

const PURGE_AFTER_MS =
  30 * 24 * 60 * 60 * 1000; // 30 days

export async function purgeOldSyncedRecords(): Promise<void> {
  await purgeAttendance(PURGE_AFTER_MS);

  logger.info(
    'Old synced attendance records purged',
  );
}