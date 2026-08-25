import {
  ChallengeType,
  LivenessChallenge,
} from '../../types/liveness.types';

import {
  LIVENESS_TIMEOUT_MS,
} from '../../config/constants';

const CHALLENGES: LivenessChallenge[] = [
  {
    type: 'blink',

    instruction: 'Blink your eyes',

    timeoutMs: LIVENESS_TIMEOUT_MS,
  },

  {
    type: 'smile',

    instruction: 'Smile',

    timeoutMs: LIVENESS_TIMEOUT_MS,
  },

  {
    type: 'turn_left',

    instruction: 'Turn your head left',

    timeoutMs: LIVENESS_TIMEOUT_MS,
  },

  {
    type: 'turn_right',

    instruction: 'Turn your head right',

    timeoutMs: LIVENESS_TIMEOUT_MS,
  },
];

export function getRandomChallenge(): LivenessChallenge {
  return CHALLENGES[
    Math.floor(
      Math.random() * CHALLENGES.length,
    )
  ];
}

export function verifyChallengeFromFace(
  challenge: ChallengeType,

  blinkAvg: number,

  isSmiling: boolean,

  headYaw: number,
): boolean {
  switch (challenge) {
    case 'blink':
      return blinkAvg < 0.2;

    case 'smile':
      return isSmiling;

    case 'turn_left':
      return headYaw < -20;

    case 'turn_right':
      return headYaw > 20;

    default:
      return false;
  }
}