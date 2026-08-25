import { getDatabase } from './database';

import { AttendanceRecord } from '../types/sync.types';

export async function logAttendance(
  record: Omit<
    AttendanceRecord,
    'synced' | 'syncAttempts'
  >,
): Promise<void> {
  const db = await getDatabase();

  await db.executeSql(
    `
      INSERT INTO attendance_log (
        id,
        user_id,
        user_name,
        timestamp,
        liveness_type,
        similarity,
        synced,
        sync_attempts
      )
      VALUES (?, ?, ?, ?, ?, ?, 0, 0);
    `,
    [
      record.id,
      record.userId,
      record.userName,
      record.timestamp,
      record.livenessChallenge,
      record.similarity,
    ],
  );
}

export async function getUnsyncedAttendance(): Promise<
  AttendanceRecord[]
> {
  const db = await getDatabase();

  const [res] = await db.executeSql(`
    SELECT *
    FROM attendance_log
    WHERE synced = 0
    ORDER BY timestamp ASC;
  `);

  const rows: AttendanceRecord[] = [];

  for (let i = 0; i < res.rows.length; i++) {
    const row = res.rows.item(i);

    rows.push({
      id: row.id,

      userId: row.user_id,
      userName: row.user_name,

      timestamp: row.timestamp,

      livenessChallenge: row.liveness_type,

      similarity: row.similarity,

      synced: false,

      syncAttempts: row.sync_attempts,
    });
  }

  return rows;
}

export async function markAttendanceSynced(
  id: string,
): Promise<void> {
  const db = await getDatabase();

  await db.executeSql(
    `
      UPDATE attendance_log
      SET synced = 1
      WHERE id = ?;
    `,
    [id],
  );
}

export async function incrementSyncAttempt(
  id: string,
): Promise<void> {
  const db = await getDatabase();

  await db.executeSql(
    `
      UPDATE attendance_log
      SET sync_attempts = sync_attempts + 1
      WHERE id = ?;
    `,
    [id],
  );
}

export async function purgeAttendance(
  olderThanMs: number,
): Promise<void> {
  const db = await getDatabase();

  const cutoff = Date.now() - olderThanMs;

  await db.executeSql(
    `
      DELETE FROM attendance_log
      WHERE synced = 1
      AND timestamp < ?;
    `,
    [cutoff],
  );
}