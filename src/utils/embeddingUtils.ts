export function cosineSimilarity(
  a: number[],
  b: number[],
): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  return dot / (Math.sqrt(normA) * Math.sqrt(normB) + 1e-7);
}

export function l2Normalize(v: number[]): number[] {
  const norm =
    Math.sqrt(v.reduce((s, x) => s + x * x, 0)) + 1e-7;

  return v.map(x => x / norm);
}

export function averageEmbeddings(
  embeddings: number[][],
): number[] {
  const size = embeddings[0].length;

  const avg = new Array(size).fill(0);

  for (const embedding of embeddings) {
    for (let i = 0; i < size; i++) {
      avg[i] += embedding[i] / embeddings.length;
    }
  }

  return l2Normalize(avg);
}