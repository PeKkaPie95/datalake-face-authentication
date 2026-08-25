import { SQLiteDatabase } from 'react-native-sqlite-storage';

export async function up(
  db: SQLiteDatabase,
): Promise<void> {
  await db.executeSql(`
    CREATE TABLE IF NOT EXISTS face_embeddings (
      id          TEXT PRIMARY KEY,
      user_id     TEXT NOT NULL,
      user_name   TEXT NOT NULL,
      vector_enc  TEXT NOT NULL,
      created_at  INTEGER NOT NULL,
      synced      INTEGER DEFAULT 0
    );
  `);

  await db.executeSql(`
    CREATE TABLE IF NOT EXISTS attendance_log (
      id              TEXT PRIMARY KEY,
      user_id         TEXT NOT NULL,
      user_name       TEXT NOT NULL,
      timestamp       INTEGER NOT NULL,
      liveness_type   TEXT NOT NULL,
      similarity      REAL NOT NULL,
      synced          INTEGER DEFAULT 0,
      sync_attempts   INTEGER DEFAULT 0
    );
  `);

  await db.executeSql(`
    CREATE TABLE IF NOT EXISTS sync_queue (
      id         TEXT PRIMARY KEY,
      type       TEXT NOT NULL,
      payload    TEXT NOT NULL,
      created_at INTEGER NOT NULL,
      attempts   INTEGER DEFAULT 0
    );
  `);
}