"""
Benchmark both liveness and face recognition TFLite models.
Run from ml/ root:
    python benchmark_all.py
"""
import time
import numpy as np
from pathlib import Path
import tensorflow as tf

LIVENESS_MODEL = "exports/tflite/liveness_v2_int8.tflite"
FACE_MODEL     = "exports/tflite/mobilefacenet_int8.tflite"
LIVE_VAL       = Path("datasets/liveness/val")
VALID_EXT      = {".jpg", ".jpeg", ".png"}

def run_benchmark(model_path, input_shape, label):
    print(f"\n── {label} ──")
    print(f"   Model: {model_path}")

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    print(f"   Input : {inp['shape']}  dtype={inp['dtype'].__name__}")
    print(f"   Output: {out['shape']}  dtype={out['dtype'].__name__}")
    model_size = Path(model_path).stat().st_size / 1e6

    def infer(data):
        d = data.astype(np.float32)
        if inp["dtype"] == np.float16:
            d = d.astype(np.float16)
        elif inp["dtype"] == np.int8:
            scale, zp = inp["quantization"]
            d = (d / scale + zp).clip(-128, 127).astype(np.int8)
        interpreter.set_tensor(inp["index"], d)
        interpreter.invoke()
        return interpreter.get_tensor(out["index"]).copy()

    # Latency
    dummy = np.random.randn(1, *input_shape).astype(np.float32)
    latencies = []
    for _ in range(200):
        t0 = time.perf_counter()
        infer(dummy)
        latencies.append((time.perf_counter() - t0) * 1000)
    latencies = np.array(latencies)

    return {
        "model_size_mb": model_size,
        "latency_mean":  latencies.mean(),
        "latency_p50":   np.percentile(latencies, 50),
        "latency_p95":   np.percentile(latencies, 95),
        "latency_p99":   np.percentile(latencies, 99),
    }

# ── Liveness ──────────────────────────────────────────────────────────────────
live_stats = run_benchmark(LIVENESS_MODEL, (128, 128, 3), "Liveness Detection")

# Accuracy on val set
interpreter = tf.lite.Interpreter(model_path=LIVENESS_MODEL)
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

import cv2
all_probs, all_labels = [], []
for label_id, class_name in [(1, "real"), (0, "spoof")]:
    class_dir = LIVE_VAL / class_name
    if not class_dir.exists():
        continue
    images = [f for f in class_dir.iterdir() if f.suffix.lower() in VALID_EXT]
    for img_path in images[:500]:
        img = cv2.imread(str(img_path))
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (128, 128)).astype(np.float32) / 127.5 - 1.0
        data = img[np.newaxis]
        if inp["dtype"] == np.float16:
            data = data.astype(np.float16)
        interpreter.set_tensor(inp["index"], data)
        interpreter.invoke()
        result = interpreter.get_tensor(out["index"]).flatten().astype(np.float32)
        if len(result) == 2:
            exp = np.exp(result - result.max())
            prob_real = float(exp[1] / exp.sum())
        else:
            prob_real = float(result[0])
        all_probs.append(prob_real)
        all_labels.append(label_id)

all_probs  = np.array(all_probs)
all_labels = np.array(all_labels)
preds = (all_probs >= 0.5).astype(int)
live_acc   = (preds == all_labels).mean()
spoof_mask = all_labels == 0
real_mask  = all_labels == 1
apcer = (preds[spoof_mask] == 1).mean() if spoof_mask.any() else 0.0
bpcer = (preds[real_mask]  == 0).mean() if real_mask.any()  else 0.0
acer  = (apcer + bpcer) / 2

try:
    from sklearn.metrics import roc_auc_score
    live_auc = roc_auc_score(all_labels, all_probs)
except:
    live_auc = 0.0

# ── Face Recognition ──────────────────────────────────────────────────────────
face_stats = run_benchmark(FACE_MODEL, (112, 112, 3), "Face Recognition")

# ── Summary ───────────────────────────────────────────────────────────────────
total_size = live_stats["model_size_mb"] + face_stats["model_size_mb"]

print()
print("=" * 60)
print("  DATALAKE 3.0 — Final Benchmark Results")
print("=" * 60)
print()
print("  LIVENESS DETECTION")
print(f"    Accuracy   : {live_acc:.4f}  {'✓ PASS' if live_acc >= 0.95 else '✗ FAIL'} (target >95%)")
print(f"    AUC        : {live_auc:.4f}")
print(f"    APCER      : {apcer:.4f}  (spoof accepted as real)")
print(f"    BPCER      : {bpcer:.4f}  (real rejected as spoof)")
print(f"    ACER       : {acer:.4f}  {'✓ PASS' if acer < 0.05 else '✗ FAIL'} (target <0.05)")
print(f"    Latency    : {live_stats['latency_mean']:.1f}ms avg  p95={live_stats['latency_p95']:.1f}ms  {'✓ PASS' if live_stats['latency_mean'] < 1000 else '✗ FAIL'} (target <1000ms)")
print(f"    Model size : {live_stats['model_size_mb']:.2f} MB")
print()
print("  FACE RECOGNITION")
print(f"    Latency    : {face_stats['latency_mean']:.1f}ms avg  p95={face_stats['latency_p95']:.1f}ms  {'✓ PASS' if face_stats['latency_mean'] < 1000 else '✗ FAIL'} (target <1000ms)")
print(f"    Model size : {face_stats['model_size_mb']:.2f} MB")
print()
print("  COMBINED")
print(f"    Total size : {total_size:.2f} MB  {'✓ PASS' if total_size < 20 else '✗ FAIL'} (target <20MB)")
print(f"    Total inf. : {live_stats['latency_mean'] + face_stats['latency_mean']:.1f}ms avg  {'✓ PASS' if (live_stats['latency_mean'] + face_stats['latency_mean']) < 1000 else '✗ FAIL'} (target <1000ms)")
print("=" * 60)
