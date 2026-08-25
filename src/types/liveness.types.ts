export type ChallengeType =
  | 'blink'
  | 'smile'
  | 'turn_left'
  | 'turn_right';

export interface LivenessChallenge {
  type: ChallengeType;
  instruction: string;
  timeoutMs: number;
}

export interface LivenessResult {
  passed: boolean;
  challenge: ChallengeType;
  completedAt: number;
}

export interface EARResult {
  left: number;
  right: number;
  avg: number;
  isBlinking: boolean;
}

export interface HeadPoseResult {
  yaw: number;
  pitch: number;
  isTurnedLeft: boolean;
  isTurnedRight: boolean;
}