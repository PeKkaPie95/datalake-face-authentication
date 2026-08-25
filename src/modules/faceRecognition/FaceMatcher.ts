import {
  FaceEmbedding,
  MatchResult,
} from '../../types/face.types';

import { cosineSimilarity } from '../../utils/embeddingUtils';

import {
  FACE_SIMILARITY_THRESHOLD,
} from '../../config/constants';

export function matchEmbedding(
  queryVector: number[],

  storedEmbeddings: FaceEmbedding[],

  threshold: number =
    FACE_SIMILARITY_THRESHOLD,
): MatchResult {
  let bestSimilarity = -1;

  let bestEmbedding: FaceEmbedding | null =
    null;

  for (const embedding of storedEmbeddings) {
    const similarity = cosineSimilarity(
      queryVector,
      embedding.vector,
    );

    if (similarity > bestSimilarity) {
      bestSimilarity = similarity;

      bestEmbedding = embedding;
    }
  }

  const matched =
    bestSimilarity >= threshold &&
    bestEmbedding !== null;

  return {
    matched,

    userId: matched
      ? bestEmbedding!.userId
      : null,

    userName: matched
      ? bestEmbedding!.userName
      : null,

    similarity: bestSimilarity,

    threshold,
  };
}