plugins {
    id("com.android.application")
    id("dev.flutter.flutter-gradle-plugin")
}

android {
    namespace = "com.gasocr.android"
    compileSdk = flutter.compileSdkVersion
    // The jni plugin (used by Serious Python) builds a small C/C++ shim with CMake/NDK.
    ndkVersion = "28.2.13676358"

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        applicationId = "com.gasocr.android"
        minSdk = flutter.minSdkVersion
        targetSdk = flutter.targetSdkVersion
        versionCode = flutter.versionCode
        versionName = flutter.versionName
        // Only 64-bit targets are built: pass `--target-platform android-arm64,android-x64`
        // (onnxruntime Android wheels do not exist for 32-bit ABIs). Do not hardcode
        // ndk.abiFilters here because it conflicts with `--split-per-abi`.
    }

    buildTypes {
        release {
            // Test app: debug signing keeps CI builds installable without secrets.
            signingConfig = signingConfigs.getByName("debug")
            isMinifyEnabled = false
            isShrinkResources = false
        }
    }

    packaging {
        jniLibs {
            // The embedded Python runtime and Android wheels produce huge ELF files;
            // compress them in the APK (Android extracts them on install).
            useLegacyPackaging = true
            // jni_flutter still emits a 32-bit helper; this app is 64-bit only.
            excludes += "**/armeabi-v7a/**"
        }
    }
}

flutter {
    source = "../.."
}
