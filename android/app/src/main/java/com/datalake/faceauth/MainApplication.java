package com.datalake.faceauth;

import android.app.Application;
import com.facebook.react.PackageList;
import com.facebook.react.ReactApplication;
import com.facebook.react.ReactNativeHost;
import com.facebook.react.ReactPackage;
import com.facebook.react.defaults.DefaultReactNativeHost;
import com.facebook.soloader.SoLoader;
import com.datalake.ml.FaceRecognitionPackage;
import java.util.List;

public class MainApplication extends Application implements ReactApplication {

    private final ReactNativeHost mReactNativeHost =
        new DefaultReactNativeHost(this) {
            @Override
            public boolean getUseDeveloperSupport() {
                return BuildConfig.DEBUG;
            }
            @Override
            protected List<ReactPackage> getPackages() {
                List<ReactPackage> packages = new PackageList(this).getPackages();
                packages.add(new FaceRecognitionPackage());
                return packages;
            }
            @Override
            protected String getJSMainModuleName() {
                return "index";
            }
            @Override
            protected boolean isHermesEnabled() {
                return true;
            }
            @Override
            protected boolean isNewArchEnabled() {
                return true;
            }
        };

    @Override
    public ReactNativeHost getReactNativeHost() {
        return mReactNativeHost;
    }

    @Override
    public com.facebook.react.ReactHost getReactHost() {
        return com.facebook.react.defaults.DefaultReactHost.getDefaultReactHost(
            getApplicationContext(), mReactNativeHost, null
        );
    }

    @Override
    public void onCreate() {
        super.onCreate();
        com.facebook.react.ReactNativeApplicationEntryPoint.loadReactNative(this);
    }
}   

