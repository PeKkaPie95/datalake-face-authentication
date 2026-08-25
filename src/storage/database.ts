import SQLite, {
  SQLiteDatabase,
} from 'react-native-sqlite-storage';

import { logger } from '../utils/logger';

import { up as v1 } from './migrations/v1_initial';
import { up as v2 } from './migrations/v2_add_liveness_log';

SQLite.enablePromise(true);

let db: SQLiteDatabase | null = null;

export async function getDatabase(): Promise<SQLiteDatabase> {
  if (db) {
    return db;
  }

  db = await SQLite.openDatabase({
    name: 'datalake_face.db',
    location: 'default',
  });

  await runMigrations(db);

  logger.info('SQLite ready');

  return db;
}

async function runMigrations(
  database: SQLiteDatabase,
): Promise<void> {
  await database.executeSql(`
    CREATE TABLE IF NOT EXISTS schema_version (
      version INTEGER NOT NULL
    );
  `);

  const [res] = await database.executeSql(`
    SELECT version
    FROM schema_version
    LIMIT 1;
  `);

  const version =
    res.rows.length > 0
      ? res.rows.item(0).version
      : 0;

  if (version < 1) {
    await v1(database);
    await setVersion(database, 1);
  }

  if (version < 2) {
    await v2(database);
    await setVersion(database, 2);
  }
}

async function setVersion(
  database: SQLiteDatabase,
  version: number,
): Promise<void> {
  await database.executeSql(`
    DELETE FROM schema_version;
  `);

  await database.executeSql(
    `
      INSERT INTO schema_version (version)
      VALUES (?);
    `,
    [version],
  );
}

export async function closeDatabase(): Promise<void> {
  if (db) {
    await db.close();
    db = null;
  }
}