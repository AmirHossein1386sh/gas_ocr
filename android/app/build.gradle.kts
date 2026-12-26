import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("dev.flutter.flutter-gradle-plugin")
}

android {
    namespace = "com.gasocr.android"
    compileSdk = flutter.compileSdkVersion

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
        // Only 64-bit targets are built: pass `--target-platform android-arm64,android-x64`.
        // Do not hardcode ndk.abiFilters here because it conflicts with `--split-per-abi`.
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
            // ONNX Runtime and OpenCV ship ~100 MB of native libraries per ABI;
            // compress them in the APK (Android extracts them on install).
            useLegacyPackaging = true
            // 64-bit only: drop the 32-bit libraries bundled in the AARs.
            excludes += "**/armeabi-v7a/**"
            excludes += "**/x86/**"
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    implementation("org.opencv:opencv:4.9.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20250517")
}

flutter {
    source = "../.."
}
