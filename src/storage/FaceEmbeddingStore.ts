import uuid from 'react-native-uuid';
import { getDatabase } from './database';
import { FaceEmbedding } from '../types/face.types';
import {
  obfuscate,
  deobfuscate,
  getOrCreateKey,
} from '../utils/cryptoUtils';

export async function saveEmbedding(
  userId: string,
  userName: string,
  vector: number[],
): Promise<FaceEmbedding> {

  const db = await getDatabase();

  const key = await getOrCreateKey();

  const enc = obfuscate(
    JSON.stringify(vector),
    key
  );

  const record: FaceEmbedding = {
    id: uuid.v4() as string,
    userId,
    userName,
    vector,
    createdAt: Date.now(),
    synced: false,
  };

  await db.executeSql(
    `INSERT INTO face_embeddings
      (id, user_id, user_name, vector_enc, created_at, synced)
     VALUES (?, ?, ?, ?, ?, 0);`,
    [
      record.id,
      userId,
      userName,
      enc,
      record.createdAt,
    ],
  );

  return record;
}

export async function getAllEmbeddings(): Promise<FaceEmbedding[]> {

  const db = await getDatabase();

  const key = await getOrCreateKey();

  const [res] = await db.executeSql(
    `SELECT * FROM face_embeddings;`
  );

  const rows: FaceEmbedding[] = [];

  for (let i = 0; i < res.rows.length; i++) {

    const row: {
      id: string;
      user_id: string;
      user_name: string;
      vector_enc: string;
      created_at: number;
      synced: number;
    } = res.rows.item(i);

    rows.push({
      id: row.id,
      userId: row.user_id,
      userName: row.user_name,
      vector: JSON.parse(
        deobfuscate(row.vector_enc, key)
      ),
      createdAt: row.created_at,
      synced: row.synced === 1,
    });
  }

  return rows;
}

export async function deleteEmbedding(
  id: string,
): Promise<void> {

  const db = await getDatabase();

  await db.executeSql(
    `DELETE FROM face_embeddings WHERE id = ?;`,
    [id],
  );
}

export async function markEmbeddingSynced(
  id: string,
): Promise<void> {

  const db = await getDatabase();

  await db.executeSql(
    `UPDATE face_embeddings
     SET synced = 1
     WHERE id = ?;`,
    [id],
  );
}

export async function getUnsyncedEmbeddings(): Promise<FaceEmbedding[]> {

  const db = await getDatabase();

  const key = await getOrCreateKey();

  const [res] = await db.executeSql(
    `SELECT * FROM face_embeddings
     WHERE synced = 0;`
  );

  const rows: FaceEmbedding[] = [];

  for (let i = 0; i < res.rows.length; i++) {

    const row: {
      id: string;
      user_id: string;
      user_name: string;
      vector_enc: string;
      created_at: number;
      synced: number;
    } = res.rows.item(i);

    rows.push({
      id: row.id,
      userId: row.user_id,
      userName: row.user_name,
      vector: JSON.parse(
        deobfuscate(row.vector_enc, key)
      ),
      createdAt: row.created_at,
      synced: false,
    });
  }

  return rows;
}