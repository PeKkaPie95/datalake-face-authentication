import EncryptedStorage from 'react-native-encrypted-storage';

const KEY_NAME = 'face_embedding_aes_key';

export async function getOrCreateKey(): Promise<string> {
  let key = await EncryptedStorage.getItem(KEY_NAME);

  if (!key) {
    // Generate a random 32-byte key as hex
    const bytes = new Uint8Array(32);

    for (let i = 0; i < 32; i++) {
      bytes[i] = Math.floor(Math.random() * 256);
    }

    key = Array.from(bytes)
      .map(b => b.toString(16).padStart(2, '0'))
      .join('');

    await EncryptedStorage.setItem(KEY_NAME, key);
  }

  return key;
}

// Simple XOR obfuscation for embedding vectors stored in SQLite.
// For production use a native AES-256 module.
export function obfuscate(
  data: string,
  key: string,
): string {
  return Array.from(data)
    .map((c, i) =>
      String.fromCharCode(
        c.charCodeAt(0) ^
          key.charCodeAt(i % key.length),
      ),
    )
    .join('');
}

export function deobfuscate(
  data: string,
  key: string,
): string {
  // XOR is symmetric
  return obfuscate(data, key);
}