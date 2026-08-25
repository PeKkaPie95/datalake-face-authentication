package com.datalake.ml;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.net.Uri;
import com.facebook.react.bridge.*;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

public class FaceRecognitionModule extends ReactContextBaseJavaModule {

    private TFLiteInterpreter interpreter;

    private static final int INPUT_SIZE    = 112;
    private static final int EMBEDDING_SIZE = 512;
    private static final String MODEL_FILE = "models/mobilefacenet_int8.tflite";

    public FaceRecognitionModule(ReactApplicationContext ctx) {
        super(ctx);
    }

    @Override
    public String getName() { return "FaceRecognition"; }

    @ReactMethod
    public void loadModel(Promise promise) {
        try {
            interpreter = new TFLiteInterpreter(getReactApplicationContext(), MODEL_FILE);
            promise.resolve("loaded");
        } catch (Exception e) {
            promise.reject("LOAD_ERROR", e.getMessage());
        }
    }

    @ReactMethod
    public void getEmbedding(
        String imageUri,
        double x, double y, double width, double height,
        Promise promise
    ) {
        try {
            if (interpreter == null) {
                interpreter = new TFLiteInterpreter(getReactApplicationContext(), MODEL_FILE);
            }

            Bitmap bmp = loadBitmap(imageUri);

            // If values are > 1.0 they are absolute pixels; otherwise normalized
            int cx, cy, cw, ch;
            if (x > 1.0 || y > 1.0 || width > 1.0 || height > 1.0) {
                cx = (int) x;
                cy = (int) y;
                cw = (int) width;
                ch = (int) height;
            } else {
                cx = (int)(x * bmp.getWidth());
                cy = (int)(y * bmp.getHeight());
                cw = (int)(width  * bmp.getWidth());
                ch = (int)(height * bmp.getHeight());
            }
            cx = Math.max(0, Math.min(cx, bmp.getWidth()  - 1));
            cy = Math.max(0, Math.min(cy, bmp.getHeight() - 1));
            cw = Math.min(cw, bmp.getWidth()  - cx);
            ch = Math.min(ch, bmp.getHeight() - cy);

            Bitmap cropped = Bitmap.createBitmap(bmp, cx, cy, cw, ch);
            Bitmap resized  = Bitmap.createScaledBitmap(cropped, INPUT_SIZE, INPUT_SIZE, true);

            float[] input = bitmapToFloat32(resized);

            float[] output = interpreter.run(input, new int[]{1, INPUT_SIZE, INPUT_SIZE, 3}, EMBEDDING_SIZE);

            // L2 normalize
            float norm = 0f;
            for (float v : output) norm += v * v;
            norm = (float) Math.sqrt(norm);
            WritableArray result = Arguments.createArray();
            for (float v : output) result.pushDouble(v / norm);

            promise.resolve(result);

        } catch (Exception e) {
            promise.reject("INFERENCE_ERROR", e.getMessage());
        }
    }

    @ReactMethod
    public void unloadModel(Promise promise) {
        if (interpreter != null) { interpreter.close(); interpreter = null; }
        promise.resolve("unloaded");
    }

    // ── helpers ──────────────────────────────────────────────────────────────

    private Bitmap loadBitmap(String uri) throws Exception {
        if (uri.startsWith("content://") || uri.startsWith("file://")) {
            InputStream is = getReactApplicationContext()
                .getContentResolver()
                .openInputStream(Uri.parse(uri));
            return BitmapFactory.decodeStream(is);
        }
        return BitmapFactory.decodeFile(uri.replace("file://", ""));
    }

    private float[] bitmapToFloat32(Bitmap bmp) {
        int w = bmp.getWidth(), h = bmp.getHeight();
        int[] pixels = new int[w * h];
        bmp.getPixels(pixels, 0, w, 0, 0, w, h);

        float[] out = new float[w * h * 3];
        int idx = 0;
        for (int px : pixels) {
            out[idx++] = (((px >> 16) & 0xFF) / 127.5f) - 1.0f; // R
            out[idx++] = (((px >>  8) & 0xFF) / 127.5f) - 1.0f; // G
            out[idx++] = (((px      ) & 0xFF) / 127.5f) - 1.0f; // B
        }
        return out;
    }
}