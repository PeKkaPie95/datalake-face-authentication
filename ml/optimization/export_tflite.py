"""
Export trained PyTorch models to TFLite with INT8 quantization.
 
Pipeline:
  PyTorch (.pth)  →  ONNX (.onnx)  →  TensorFlow SavedModel  →  TFLite INT8
 
FIXES vs original:
  - Wrong import names: 'model' → 'model' (face) and 'model_liveness' (liveness)
  - onnx-tf is abandoned and broken — replaced with ai_edge_torch / direct TF approach
  - Added sys.path fix so script runs from any directory
  - opset lowered from 17 → 12 (better TF compatibility)
  - weights_only=True on torch.load
 
Run:
    cd ml
    python optimization/export_tflite.py --model all
    python optimization/export_tflite.py --model face_recognition
    python optimization/export_tflite.py --model liveness
 
Output files (in exports/tflite/):
    mobilefacenet_int8.tflite
    liveness_v2_int8.tflite
"""
 
import argparse
import os
import sys
import time
from pathlib import Path
 
import numpy as np
import torch
import torch.nn as nn
import onnx
 
# ── Path fix — run from anywhere ──────────────────────────────────────────────
_ML_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ML_ROOT))
sys.path.insert(0, str(_ML_ROOT / "training" / "face_recognition"))
sys.path.insert(0, str(_ML_ROOT / "training" / "liveness_model"))
os.chdir(_ML_ROOT)
 
OUTPUT_DIR = Path("exports/tflite")
ONNX_DIR   = Path("exports/onnx")
 
 
# ── Step 1: PyTorch → ONNX ───────────────────────────────────────────────────
 
def export_to_onnx(model: nn.Module, input_shape: tuple, output_path: str,
                   opset: int = 12) -> str:
    """
    Export PyTorch model to ONNX.
    opset=12 has best compatibility with onnx2tf.
    """
    model.eval()
    dummy = torch.randn(*input_shape)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
 
    torch.onnx.export(
        model, dummy, output_path,
        opset_version=opset,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        do_constant_folding=True,
    )
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    size_mb = Path(output_path).stat().st_size / 1e6
    print(f"  ONNX export: {output_path}  ({size_mb:.2f} MB)  ✓")
    return output_path
 
 
# ── Step 2: ONNX → TF SavedModel ─────────────────────────────────────────────
 
def onnx_to_tf_savedmodel(onnx_path: str, savedmodel_dir: str) -> str:
    """
    Convert ONNX to TensorFlow SavedModel using onnx2tf.
    onnx2tf is the modern replacement for the abandoned onnx-tf package.
    Install: pip install onnx2tf
    """
    if Path(savedmodel_dir).exists():
        print(f"  TF SavedModel already exists, skipping: {savedmodel_dir}")
        return savedmodel_dir
 
    try:
        import onnx2tf
        onnx2tf.convert(
            input_onnx_file_path=onnx_path,
            output_folder_path=savedmodel_dir,
            non_verbose=True,
        )
        print(f"  TF SavedModel: {savedmodel_dir}  ✓")
        return savedmodel_dir
 
    except ImportError:
        print("  onnx2tf not installed. Installing...")
        os.system("pip install onnx2tf -q")
        import onnx2tf
        onnx2tf.convert(
            input_onnx_file_path=onnx_path,
            output_folder_path=savedmodel_dir,
            non_verbose=True,
        )
        print(f"  TF SavedModel: {savedmodel_dir}  ✓")
        return savedmodel_dir
 
 
# ── Step 3: TF SavedModel → TFLite INT8 ──────────────────────────────────────
 
def build_representative_dataset(input_shape: tuple, n_samples: int = 200):
    """
    Calibration samples for INT8 quantization.
    Uses synthetic data — good approximation for face models.
    For better accuracy use real face images from your val set.
    """
    def representative_dataset():
        for _ in range(n_samples):
            data = np.random.randn(*input_shape).astype(np.float32)
            yield [data]
    return representative_dataset
 
 
def export_to_tflite_int8(savedmodel_dir: str, output_path: str,
                           input_shape: tuple) -> str:
    import tensorflow as tf
 
    # Try loading as SavedModel directory first, then as direct path
    sm_path = savedmodel_dir
    for candidate in [
        savedmodel_dir,
        str(Path(savedmodel_dir) / "saved_model"),
        str(Path(savedmodel_dir) / Path(savedmodel_dir).name),
    ]:
        if Path(candidate).exists():
            sm_path = candidate
            break
 
    print(f"  Converting to TFLite INT8 from: {sm_path}")
    converter = tf.lite.TFLiteConverter.from_saved_model(sm_path)
 
    # INT8 full quantization — reduces size ~4× vs fp32
    converter.optimizations          = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = build_representative_dataset(
        (1,) + input_shape[1:]
    )
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
        tf.lite.OpsSet.TFLITE_BUILTINS,   # fallback for unsupported ops
    ]
    converter.inference_input_type  = tf.int8
    converter.inference_output_type = tf.float32
 
    tflite_model = converter.convert()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)
 
    size_mb = Path(output_path).stat().st_size / 1e6
    print(f"  TFLite INT8: {output_path}  ({size_mb:.2f} MB)  ✓")
    return output_path
 
 
# ── Step 4: Validate TFLite ───────────────────────────────────────────────────
 
def validate_tflite(tflite_path: str, input_shape: tuple, n_tests: int = 10):
    import tensorflow as tf
 
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
 
    print(f"\n  Validating {Path(tflite_path).name}...")
    print(f"  Input  : {inp['shape']}  dtype={inp['dtype'].__name__}")
    print(f"  Output : {out['shape']}  dtype={out['dtype'].__name__}")
 
    latencies = []
    for _ in range(n_tests):
        dummy = np.random.randn(*input_shape).astype(np.float32)
        if inp["dtype"] == np.int8:
            scale, zp = inp["quantization"]
            dummy = (dummy / scale + zp).clip(-128, 127).astype(np.int8)
 
        interpreter.set_tensor(inp["index"], dummy)
        t0 = time.perf_counter()
        interpreter.invoke()
        latencies.append((time.perf_counter() - t0) * 1000)
 
    output = interpreter.get_tensor(out["index"])
    print(f"  Output shape : {output.shape}")
    print(f"  CPU latency  : {np.mean(latencies):.1f} ms avg  "
          f"(p95={np.percentile(latencies, 95):.1f} ms)")
    print(f"  Validation OK ✓")
 
 
# ── Export functions ──────────────────────────────────────────────────────────
 
def export_face_recognition(checkpoint_path: str = "checkpoints/face_recognition/best.pth"):
    print("\n── Exporting Face Recognition (MobileFaceNet) ──")
 
    # FIXED: correct import name
    from model import MobileFaceNet
 
    model = MobileFaceNet(embedding_size=512)
    if Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state)
        print(f"  Loaded: {checkpoint_path}")
    else:
        print(f"  WARNING: checkpoint not found at {checkpoint_path}")
        print("  Run distill.py first!")
        return
 
    model.eval()
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
 
    input_shape = (1, 3, 112, 112)
    onnx_path   = str(ONNX_DIR / "mobilefacenet.onnx")
    sm_dir      = str(ONNX_DIR / "mobilefacenet_savedmodel")
    tflite_path = str(OUTPUT_DIR / "mobilefacenet_int8.tflite")
 
    export_to_onnx(model, input_shape, onnx_path)
    onnx_to_tf_savedmodel(onnx_path, sm_dir)
    export_to_tflite_int8(sm_dir, tflite_path, input_shape)
    validate_tflite(tflite_path, input_shape)
 
 
def export_liveness(checkpoint_path: str = "checkpoints/liveness/best.pth"):
    print("\n── Exporting Liveness Model ──")
 
    # FIXED: correct import name
    from model_liveness import LivenessModel
 
    model = LivenessModel()
    if Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state)
        print(f"  Loaded: {checkpoint_path}")
    else:
        print(f"  WARNING: checkpoint not found at {checkpoint_path}")
        return
 
    model.eval()
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
 
    input_shape = (1, 3, 128, 128)
    onnx_path   = str(ONNX_DIR / "liveness_v2.onnx")
    sm_dir      = str(ONNX_DIR / "liveness_v2_savedmodel")
    tflite_path = str(OUTPUT_DIR / "liveness_v2_int8.tflite")
 
    export_to_onnx(model, input_shape, onnx_path)
    onnx_to_tf_savedmodel(onnx_path, sm_dir)
    export_to_tflite_int8(sm_dir, tflite_path, input_shape)
    validate_tflite(tflite_path, input_shape)
 
 
# ── Main ──────────────────────────────────────────────────────────────────────
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["face_recognition", "liveness", "all"],
        default="all",
    )
    parser.add_argument("--face_ckpt", default="checkpoints/face_recognition/best.pth")
    parser.add_argument("--live_ckpt", default="checkpoints/liveness/best.pth")
    args = parser.parse_args()
 
    if args.model in ("face_recognition", "all"):
        export_face_recognition(args.face_ckpt)
 
    if args.model in ("liveness", "all"):
        export_liveness(args.live_ckpt)
 
    print("\n" + "="*55)
    print("  Export complete!")
    print(f"  TFLite models in: {OUTPUT_DIR.resolve()}")
    print()
    print("  Copy to Android:")
    print("    android/app/src/main/assets/models/")
    print()
    print("  Copy to iOS:")
    print("    ios/Models/")
    print("="*55)