package com.facebook.react.internal.featureflags

object ReactNativeFeatureFlagsCxxInterop {
    @JvmStatic fun override(accessor: ReactNativeFeatureFlagsAccessor) {}
    @JvmStatic fun dangerouslyReset() {}
    @JvmStatic fun enableBridgelessArchitecture(): Boolean = false
    @JvmStatic fun enableFabricRenderer(): Boolean = false
    @JvmStatic fun useTurboModules(): Boolean = false
    @JvmStatic fun commonTestFlag(): Boolean = false
    @JvmStatic fun useModernEventSystem(): Boolean = false
}