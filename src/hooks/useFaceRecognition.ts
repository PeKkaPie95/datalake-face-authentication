import { useState, useCallback } from 'react';
import { MatchResult } from '../types/face.types';
import { detectFace, getEmbedding, matchEmbedding } from '../modules/faceRecognition';
import { getAllEmbeddings } from '../storage/FaceEmbeddingStore';

export function useFaceRecognition() {
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError]               = useState<string | null>(null);

  const authenticate = useCallback(async (
    imageUri: string,
  ): Promise<MatchResult | null> => {
    setIsProcessing(true);
    setError(null);

    try {
      const face = await detectFace(imageUri);
      if (!face) { setError('No face detected'); return null; }

      // Pass URI + box — preprocessing happens natively
      const embedding = await getEmbedding(imageUri, face.box);

      const storedEmbeddings = await getAllEmbeddings();
      return matchEmbedding(embedding, storedEmbeddings);

    } catch (e: any) {
      setError(e.message);
      return null;
    } finally {
      setIsProcessing(false);
    }
  }, []);

  return { authenticate, isProcessing, error };
}