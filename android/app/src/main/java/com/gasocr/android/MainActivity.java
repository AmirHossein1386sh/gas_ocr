package com.gasocr.android;

import com.gasocr.android.bridge.EngineBridge;

import io.flutter.embedding.android.FlutterActivity;
import io.flutter.embedding.engine.FlutterEngine;

public class MainActivity extends FlutterActivity {
    @Override
    public void configureFlutterEngine(FlutterEngine flutterEngine) {
        super.configureFlutterEngine(flutterEngine);
        EngineBridge.register(this, flutterEngine.getDartExecutor().getBinaryMessenger());
    }
}
