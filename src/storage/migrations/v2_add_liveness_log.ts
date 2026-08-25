import { SQLiteDatabase } from 'react-native-sqlite-storage';

export async function up(
  db: SQLiteDatabase,
): Promise<void> {
  await db.executeSql(`
    CREATE TABLE IF NOT EXISTS liveness_log (
      id          TEXT PRIMARY KEY,
      user_id     TEXT NOT NULL,
      challenge   TEXT NOT NULL,
      passed      INTEGER NOT NULL,
      timestamp   INTEGER NOT NULL
    );
  `);
}