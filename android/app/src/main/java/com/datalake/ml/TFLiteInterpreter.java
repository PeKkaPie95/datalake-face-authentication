package com.datalake.ml;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.gpu.CompatibilityList;
import org.tensorflow.lite.gpu.GpuDelegate;
import org.tensorflow.lite.nnapi.NnApiDelegate;

import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;

public class TFLiteInterpreter {
    private Interpreter interpreter;
    private NnApiDelegate nnApiDelegate;
    private GpuDelegate gpuDelegate;

    public TFLiteInterpreter(Context ctx, String modelFile) throws IOException {
        MappedByteBuffer model = loadModelFile(ctx, modelFile);

        Interpreter.Options opts = new Interpreter.Options();

        try {
            nnApiDelegate = new NnApiDelegate();
            opts.addDelegate(nnApiDelegate);
        } catch (Exception e) {
            CompatibilityList cl = new CompatibilityList();

            if (cl.isDelegateSupportedOnThisDevice()) {
                gpuDelegate = new GpuDelegate();
                opts.addDelegate(gpuDelegate);
            }
        }

        opts.setNumThreads(4);

        interpreter = new Interpreter(model, opts);
    }

    public float[] run(float[] input, int[] inputShape, int outputSize) {
        ByteBuffer buffer = ByteBuffer
                .allocateDirect(input.length * 4)
                .order(ByteOrder.nativeOrder());

        buffer.asFloatBuffer().put(input);

        Object[] inputs = { buffer };

        float[][] output = new float[1][outputSize];

        interpreter.runForMultipleInputsOutputs(
                inputs,
                java.util.Collections.singletonMap(0, output)
        );

        return output[0];
    }

    private MappedByteBuffer loadModelFile(Context ctx, String filename) throws IOException {
        AssetFileDescriptor fd = ctx.getAssets().openFd(filename);

        FileInputStream fis = new FileInputStream(fd.getFileDescriptor());

        return fis.getChannel().map(
                FileChannel.MapMode.READ_ONLY,
                fd.getStartOffset(),
                fd.getDeclaredLength()
        );
    }

    public void close() {
        if (interpreter != null) {
            interpreter.close();
        }

        if (nnApiDelegate != null) {
            nnApiDelegate.close();
        }

        if (gpuDelegate != null) {
            gpuDelegate.close();
        }
    }
}