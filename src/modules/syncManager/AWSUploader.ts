import {
  API_GATEWAY_URL,
} from '../../config/awsConfig';

import {
  AttendanceRecord,
} from '../../types/sync.types';

import { logger } from '../../utils/logger';

export async function uploadAttendanceBatch(
  records: AttendanceRecord[],
): Promise<boolean> {
  try {
    const response = await fetch(
      `${API_GATEWAY_URL}/attendance/sync`,
      {
        method: 'POST',

        headers: {
          'Content-Type':
            'application/json',
        },

        body: JSON.stringify({
          records,
        }),
      },
    );

    if (!response.ok) {
      throw new Error(
        `HTTP ${response.status}`,
      );
    }

    logger.info(
      `Synced ${records.length} attendance records`,
    );

    return true;
  } catch (error) {
    logger.error(
      'Sync failed:',
      error,
    );

    return false;
  }
}