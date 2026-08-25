import {
  StackNavigationProp,
} from '@react-navigation/stack';

export type RootStackParamList = {
  Splash: undefined;

  Enrollment: undefined;

  Authentication: undefined;

  Liveness: {
    userId: string;
    userName: string;
  };

  Success: {
    userName: string;
    similarity: number;
  };

  SyncStatus: undefined;
};

export type NavProp<
  T extends keyof RootStackParamList,
> = StackNavigationProp<
  RootStackParamList,
  T
>;