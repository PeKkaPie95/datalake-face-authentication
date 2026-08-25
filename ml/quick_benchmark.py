"""
Quick liveness benchmark — handles float16 TFLite from onnx2tf.
Run from ml/ root:
    python quick_benchmark.py
"""
import time
import numpy as np
import cv2
from pathlib import Path

LIVE_MODEL  = "exports/tflite/liveness_v2_int8.tflite"
LIVE_VAL    = Path("datasets/liveness/val")
VALID_EXT   = {".jpg", ".jpeg", ".png"}

import tensorflow as tf

# ── Load model ────────────────────────────────────────────────────────────────
print(f"\nLoading: {LIVE_MODEL}")
interpreter = tf.lite.Interpreter(model_path=LIVE_MODEL)
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]
print(f"  Input  : {inp['shape']}  dtype={inp['dtype'].__name__}")
print(f"  Output : {out['shape']}  dtype={out['dtype'].__name__}")

def run_inference(img_array):
    """Run one inference. Handles float32/float16/int8 input types."""
    data = img_array.astype(np.float32)
    if inp["dtype"] == np.float16:
        data = data.astype(np.float16)
    elif inp["dtype"] == np.int8:
        scale, zp = inp["quantization"]
        data = (data / scale + zp).clip(-128, 127).astype(np.int8)
    interpreter.set_tensor(inp["index"], data)
    interpreter.invoke()
    result = interpreter.get_tensor(out["index"]).copy()
    return result

def preprocess(img_path, size=128):
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size)).astype(np.float32) / 127.5 - 1.0
    return img[np.newaxis]  # (1, H, W, C)

# ── Latency benchmark ─────────────────────────────────────────────────────────
print("\nLatency benchmark (100 runs, random input)...")
dummy = np.random.randn(1, 128, 128, 3).astype(np.float32)
latencies = []
for _ in range(100):
    t0 = time.perf_counter()
    run_inference(dummy)
    latencies.append((time.perf_counter() - t0) * 1000)
latencies = np.array(latencies)
print(f"  Mean   : {latencies.mean():.1f} ms")
print(f"  P50    : {np.percentile(latencies, 50):.1f} ms")
print(f"  P95    : {np.percentile(latencies, 95):.1f} ms")

# ── Accuracy benchmark ────────────────────────────────────────────────────────
print("\nAccuracy benchmark on val set...")
all_probs, all_labels = [], []

for label, class_name in [(1, "real"), (0, "spoof")]:
    class_dir = LIVE_VAL / class_name
    if not class_dir.exists():
        print(f"  Missing: {class_dir}")
        continue
    images = [f for f in class_dir.iterdir() if f.suffix.lower() in VALID_EXT]
    print(f"  {class_name}: {len(images)} images")
    for img_path in images[:500]:
        img = preprocess(img_path)
        if img is None:
            continue
        result = run_inference(img).flatten().astype(np.float32)
        # Handle both [prob_spoof, prob_real] and [single_score] outputs
        if len(result) == 2:
            exp = np.exp(result - result.max())
            prob_real = float(exp[1] / exp.sum())
        else:
            prob_real = float(result[0])
        all_probs.append(prob_real)
        all_labels.append(label)

all_probs  = np.array(all_probs)
all_labels = np.array(all_labels)
preds      = (all_probs >= 0.5).astype(int)
acc        = (preds == all_labels).mean()

spoof_mask = all_labels == 0
real_mask  = all_labels == 1
apcer = (preds[spoof_mask] == 1).mean() if spoof_mask.any() else 0.0
bpcer = (preds[real_mask]  == 0).mean() if real_mask.any()  else 0.0
acer  = (apcer + bpcer) / 2

try:
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(all_labels, all_probs)
except:
    auc = 0.0

print(f"\n{'='*50}")
print("  Liveness Benchmark Results")
print(f"{'='*50}")
print(f"  Accuracy : {acc:.4f}")
print(f"  AUC      : {auc:.4f}")
print(f"  APCER    : {apcer:.4f}  (spoof accepted as real)")
print(f"  BPCER    : {bpcer:.4f}  (real rejected as spoof)")
print(f"  ACER     : {acer:.4f}  (target < 0.05)")
print(f"  Latency  : {latencies.mean():.1f} ms avg  (p95={np.percentile(latencies,95):.1f} ms)")
print(f"  Model size: {Path(LIVE_MODEL).stat().st_size/1e6:.2f} MB")
print(f"{'='*50}")
print(f"  Target >95% accuracy : {'PASS' if acc >= 0.95 else 'FAIL'}")
print(f"  Target ACER < 0.05   : {'PASS' if acer < 0.05 else 'FAIL'}")
print(f"  Target <1000ms       : {'PASS' if latencies.mean() < 1000 else 'FAIL'}")
print(f"{'='*50}")
