"""
Export trained models to CoreML .mlpackage format for iOS.

Enables Apple Neural Engine acceleration on A12+ chips.
Falls back to CPU on older devices — still fast.

Run:
    python optimization/export_coreml.py

Output (in exports/coreml/):
    MobileFaceNet.mlpackage
    LivenessV2.mlpackage
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "training/face_recognition")
sys.path.insert(0, "training/liveness_model")

OUTPUT_DIR = Path("exports/coreml")
ONNX_DIR   = Path("exports/onnx")


def export_to_coreml(onnx_path: str, output_path: str,
                     input_shape: tuple, description: str):
    """
    Convert ONNX model → CoreML .mlpackage.
    Uses float16 precision (optimal for Apple Neural Engine).
    """
    try:
        import coremltools as ct
    except ImportError:
        print("Installing coremltools...")
        import os; os.system("pip install coremltools -q")
        import coremltools as ct

    print(f"\n── Converting {Path(onnx_path).stem} to CoreML ──")

    # Load ONNX and convert
    # Using float16 compute precision for Neural Engine
    model = ct.convert(
        onnx_path,
        convert_to="mlprogram",               # .mlpackage format (iOS 15+)
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS15,
        inputs=[
            ct.TensorType(
                name="input",
                shape=input_shape,
                dtype=np.float32,
            )
        ],
        outputs=[ct.TensorType(name="output", dtype=np.float32)],
    )

    # Add metadata
    model.author      = "Datalake Face Auth"
    model.short_description = description
    model.version     = "1.0"

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)

    # Report size
    import os
    size_mb = sum(
        f.stat().st_size
        for f in Path(output_path).rglob("*")
        if f.is_file()
    ) / 1e6
    print(f"  Saved: {output_path}  ({size_mb:.2f} MB)")

    # Quick validation
    print("  Validating...")
    dummy = np.random.randn(*input_shape).astype(np.float32)
    out   = model.predict({"input": dummy})
    output_key = list(out.keys())[0]
    print(f"  Output shape: {out[output_key].shape}  ✓")

    return output_path


def export_face_recognition():
    onnx_path   = str(ONNX_DIR / "mobilefacenet.onnx")
    output_path = str(OUTPUT_DIR / "MobileFaceNet.mlpackage")

    if not Path(onnx_path).exists():
        print(f"ONNX file not found: {onnx_path}")
        print("Run export_tflite.py first to generate ONNX files.")
        return

    export_to_coreml(
        onnx_path   = onnx_path,
        output_path = output_path,
        input_shape = (1, 3, 112, 112),
        description = "MobileFaceNet face embedding model. "
                      "Input: 112x112 RGB face image, normalised to [-1,1]. "
                      "Output: 512-d L2-normalised embedding.",
    )


def export_liveness():
    onnx_path   = str(ONNX_DIR / "liveness_v2.onnx")
    output_path = str(OUTPUT_DIR / "LivenessV2.mlpackage")

    if not Path(onnx_path).exists():
        print(f"ONNX file not found: {onnx_path}")
        print("Run export_tflite.py first to generate ONNX files.")
        return

    export_to_coreml(
        onnx_path   = onnx_path,
        output_path = output_path,
        input_shape = (1, 3, 128, 128),
        description = "Liveness detection model. "
                      "Input: 128x128 RGB face crop, normalised to [-1,1]. "
                      "Output: [spoof_prob, real_prob]. Threshold real_prob >= 0.5.",
    )


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    export_face_recognition()
    export_liveness()

    print("\n✓ CoreML export complete.")
    print("Files saved to:", OUTPUT_DIR)
    print("\nCopy these to your iOS project:")
    print("  ios/Models/MobileFaceNet.mlpackage")
    print("  ios/Models/LivenessV2.mlpackage")
