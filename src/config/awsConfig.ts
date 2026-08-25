import { Amplify } from 'aws-amplify';

export const configureAWS = () => {
  Amplify.configure({
    Auth: {
      Cognito: {
        userPoolId: '',
        userPoolClientId: '',
      },
    },

    Storage: {
      S3: {
        region: 'ap-south-1',
        bucket: 'datalake-face-auth',
      },
    },
  });
};

export const API_GATEWAY_URL = Platform.select({
  android: 'http://172.23.37.231:3000',
  ios: 'http://localhost:3000',
})!;