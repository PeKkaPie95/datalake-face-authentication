const isDev = __DEV__;

export const logger = {
  info: (...a: unknown[]) =>
    isDev && console.log('[INFO]', ...a),

  warn: (...a: unknown[]) =>
    isDev && console.warn('[WARN]', ...a),

  error: (...a: unknown[]) =>
    console.error('[ERROR]', ...a),
};