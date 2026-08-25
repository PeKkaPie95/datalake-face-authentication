import { useState, useCallback } from 'react';
import { LivenessChallenge, LivenessResult } from '../types/liveness.types';
import { getRandomChallenge, verifyChallengeFromFace } from '../modules/livenessDetection';
import { classifyLiveness } from '../modules/livenessDetection/LivenessDetectionBridge';
import { detectFace } from '../modules/faceRecognition';

export function useLivenessDetection() {
  const [challenge, setChallenge] = useState<LivenessChallenge | null>(null);
  const [result, setResult]       = useState<LivenessResult | null>(null);
  const [isChecking, setIsChecking] = useState(false);

  const startChallenge = useCallback(() => {
    setChallenge(getRandomChallenge());
    setResult(null);
  }, []);

  const checkFrame = useCallback(async (
    imageUri: string,
  ): Promise<boolean> => {
    if (!challenge) return false;
    setIsChecking(true);

    try {
      const face = await detectFace(imageUri);
      if (!face) return false;

      // 1. Passive ML liveness check (spoofing detection)
      const passive = await classifyLiveness(imageUri, face.box);
      if (!passive.isLive) return false; // Reject photo/screen attacks

      // 2. Active gesture check
      const passed = verifyChallengeFromFace(
        challenge.type,
        (face.leftEyeOpenProbability + face.rightEyeOpenProbability) / 2,
        (face.smilingProbability ?? 0) >= 0.5,
        face.headEulerAngleY,
      );

      if (passed) {
        setResult({ passed: true, challenge: challenge.type, completedAt: Date.now() });
      }

      return passed;
    } finally {
      setIsChecking(false);
    }
  }, [challenge]);

  return { challenge, result, isChecking, startChallenge, checkFrame };
}