export interface FaceBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface FaceLandmark {
  x: number;
  y: number;
}

export interface DetectedFace {
  box: FaceBox;
  landmarks: FaceLandmark[];
  headEulerAngleY: number; // yaw
  headEulerAngleX: number; // pitch
  leftEyeOpenProbability: number;
  rightEyeOpenProbability: number;
  smilingProbability: number;
}

export interface FaceEmbedding {
  id: string;
  userId: string;
  userName: string;
  vector: number[];
  createdAt: number;
  synced: boolean;
}

export interface MatchResult {
  matched: boolean;
  userId: string | null;
  userName: string | null;
  similarity: number;
  threshold: number;
}