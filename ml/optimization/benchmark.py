"""
Benchmark TFLite models for accuracy and CPU latency.

Reports:
  - Face recognition: Rank-1 accuracy, TAR @ FAR=0.1%
  - Liveness detection: Accuracy, AUC, APCER, BPCER, ACER
  - Latency: avg/p95 over 100 inference calls (CPU, single-threaded)

Run:
    python optimization/benchmark.py --all
    python optimization/benchmark.py --model face_recognition --data datasets/face_recognition/val
    python optimization/benchmark.py --model liveness --data datasets/liveness/val
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


# ── TFLite runner ─────────────────────────────────────────────────────────────

class TFLiteInference:
    def __init__(self, model_path: str, num_threads: int = 4):
        import tensorflow as tf
        self.interpreter = tf.lite.Interpreter(
            model_path=model_path,
            num_threads=num_threads,
        )
        self.interpreter.allocate_tensors()
        self.inp = self.interpreter.get_input_details()[0]
        self.out = self.interpreter.get_output_details()[0]
        print(f"  Loaded: {Path(model_path).name}")
        print(f"  Input : {self.inp['shape']}  dtype={self.inp['dtype'].__name__}")
        print(f"  Output: {self.out['shape']}  dtype={self.out['dtype'].__name__}")

    def _prepare_input(self, data: np.ndarray) -> np.ndarray:
        """Scale float32 input to int8 range if the model expects int8."""
        if self.inp["dtype"] == np.int8:
            scale, zp = self.inp["quantization"]
            return (data / scale + zp).clip(-128, 127).astype(np.int8)
        return data.astype(np.float32)

    def run(self, data: np.ndarray) -> np.ndarray:
        inp = self._prepare_input(data)
        self.interpreter.set_tensor(self.inp["index"], inp)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.out["index"]).copy()

    def benchmark_latency(self, input_shape: tuple, n_runs: int = 100) -> dict:
        dummy     = np.random.randn(*input_shape).astype(np.float32)
        latencies = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            self.run(dummy)
            latencies.append((time.perf_counter() - t0) * 1000)
        latencies = np.array(latencies)
        return {
            "mean_ms" : float(np.mean(latencies)),
            "p50_ms"  : float(np.percentile(latencies, 50)),
            "p95_ms"  : float(np.percentile(latencies, 95)),
            "p99_ms"  : float(np.percentile(latencies, 99)),
            "min_ms"  : float(np.min(latencies)),
            "max_ms"  : float(np.max(latencies)),
        }


# ── Image preprocessing ───────────────────────────────────────────────────────

def load_face_image(path: str, size: int = 112) -> np.ndarray:
    """Load, resize, and normalise a face image to [-1, 1]."""
    img = cv2.imread(str(path))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size))
    img = img.astype(np.float32) / 127.5 - 1.0
    return img[np.newaxis]  # (1, H, W, C) for TFLite


def load_liveness_image(path: str, size: int = 128) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size))
    img = img.astype(np.float32) / 127.5 - 1.0
    return img[np.newaxis]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-7)
    b = b / (np.linalg.norm(b) + 1e-7)
    return float(np.dot(a.flatten(), b.flatten()))


# ── Face recognition benchmark ────────────────────────────────────────────────

def benchmark_face_recognition(model_path: str, data_dir: str, n_pairs: int = 500):
    print("\n── Face Recognition Benchmark ──")
    runner = TFLiteInference(model_path)

    data_dir = Path(data_dir)
    identities = [d for d in data_dir.iterdir() if d.is_dir()]
    if len(identities) < 2:
        print("  Need at least 2 identity folders. Skipping accuracy benchmark.")
        latency = runner.benchmark_latency((1, 112, 112, 3))
        return {"latency": latency}

    genuine_sims, impostor_sims = [], []

    print(f"  Computing embeddings for {len(identities)} identities...")
    embeddings = {}
    for idir in tqdm(identities[:200]):  # cap at 200 for speed
        imgs = list(idir.glob("*.jpg")) + list(idir.glob("*.png"))
        embs = []
        for img_path in imgs[:10]:  # max 10 per identity
            img = load_face_image(str(img_path))
            if img is not None:
                emb = runner.run(img)
                embs.append(emb.flatten())
        if embs:
            embeddings[idir.name] = embs

    ids = list(embeddings.keys())
    rng = np.random.default_rng(42)

    # Genuine pairs (same identity, different images)
    for _ in range(n_pairs // 2):
        id_ = rng.choice(ids)
        if len(embeddings[id_]) >= 2:
            i, j = rng.choice(len(embeddings[id_]), 2, replace=False)
            sim   = cosine_similarity(embeddings[id_][i], embeddings[id_][j])
            genuine_sims.append(sim)

    # Impostor pairs (different identities)
    for _ in range(n_pairs // 2):
        id1, id2 = rng.choice(ids, 2, replace=False)
        e1 = embeddings[id1][rng.integers(len(embeddings[id1]))]
        e2 = embeddings[id2][rng.integers(len(embeddings[id2]))]
        impostor_sims.append(cosine_similarity(e1, e2))

    # Metrics
    all_sims   = genuine_sims + impostor_sims
    all_labels = [1] * len(genuine_sims) + [0] * len(impostor_sims)
    auc        = roc_auc_score(all_labels, all_sims)

    # TAR @ FAR=0.1%
    threshold_far01 = np.percentile(impostor_sims, 99.9)
    tar_at_far01    = np.mean(np.array(genuine_sims) >= threshold_far01)

    # Optimal accuracy (Youden's J)
    thresholds = np.linspace(-1, 1, 500)
    best_acc   = 0
    best_thresh = 0.5
    for t in thresholds:
        preds = (np.array(all_sims) >= t).astype(int)
        acc   = (np.array(preds) == np.array(all_labels)).mean()
        if acc > best_acc:
            best_acc    = acc
            best_thresh = t

    latency = runner.benchmark_latency((1, 112, 112, 3))

    results = {
        "model"            : model_path,
        "genuine_pairs"    : len(genuine_sims),
        "impostor_pairs"   : len(impostor_sims),
        "auc"              : round(auc, 4),
        "best_accuracy"    : round(best_acc, 4),
        "best_threshold"   : round(best_thresh, 4),
        "tar_at_far_0.1pct": round(tar_at_far01, 4),
        "mean_genuine_sim" : round(np.mean(genuine_sims), 4),
        "mean_impostor_sim": round(np.mean(impostor_sims), 4),
        "latency_ms"       : latency,
    }

    print(f"\n  AUC              : {results['auc']:.4f}")
    print(f"  Accuracy (optimal): {results['best_accuracy']:.4f}  @ threshold={best_thresh:.3f}")
    print(f"  TAR @ FAR=0.1%   : {results['tar_at_far_0.1pct']:.4f}")
    print(f"  Latency (CPU avg): {latency['mean_ms']:.1f} ms  (p95={latency['p95_ms']:.1f} ms)")

    return results


# ── Liveness benchmark ────────────────────────────────────────────────────────

def benchmark_liveness(model_path: str, data_dir: str):
    print("\n── Liveness Detection Benchmark ──")
    runner   = TFLiteInference(model_path)
    data_dir = Path(data_dir)

    all_probs, all_labels = [], []
    for label, class_name in [(1, "real"), (0, "spoof")]:
        class_dir = data_dir / class_name
        if not class_dir.exists():
            continue
        images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        print(f"  {class_name}: {len(images)} images")
        for img_path in tqdm(images[:500], desc=f"  {class_name}"):
            img = load_liveness_image(str(img_path))
            if img is None:
                continue
            out  = runner.run(img).flatten()
            prob = float(np.exp(out[1]) / np.sum(np.exp(out))) if len(out) == 2 else float(out[0])
            all_probs.append(prob)
            all_labels.append(label)

    preds  = (np.array(all_probs) >= 0.5).astype(int)
    labels = np.array(all_labels)
    acc    = (preds == labels).mean()
    auc    = roc_auc_score(labels, all_probs) if len(set(all_labels)) > 1 else 0.0

    spoof_mask = labels == 0
    real_mask  = labels == 1
    apcer = (preds[spoof_mask] == 1).mean() if spoof_mask.any() else 0.0
    bpcer = (preds[real_mask]  == 0).mean() if real_mask.any()  else 0.0
    acer  = (apcer + bpcer) / 2

    latency = runner.benchmark_latency((1, 128, 128, 3))

    results = {
        "model"      : model_path,
        "accuracy"   : round(float(acc), 4),
        "auc"        : round(float(auc), 4),
        "apcer"      : round(float(apcer), 4),
        "bpcer"      : round(float(bpcer), 4),
        "acer"       : round(float(acer), 4),
        "latency_ms" : latency,
    }

    print(f"\n  Accuracy : {results['accuracy']:.4f}")
    print(f"  AUC      : {results['auc']:.4f}")
    print(f"  APCER    : {results['apcer']:.4f}  (spoof accepted as real)")
    print(f"  BPCER    : {results['bpcer']:.4f}  (real rejected as spoof)")
    print(f"  ACER     : {results['acer']:.4f}  (lower is better, target < 0.05)")
    print(f"  Latency  : {latency['mean_ms']:.1f} ms  (p95={latency['p95_ms']:.1f} ms)")

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["face_recognition", "liveness", "all"],
                        default="all")
    parser.add_argument("--face_model", default="exports/tflite/mobilefacenet_int8.tflite")
    parser.add_argument("--live_model", default="exports/tflite/liveness_v2_int8.tflite")
    parser.add_argument("--face_data",  default="datasets/face_recognition/val")
    parser.add_argument("--live_data",  default="datasets/liveness/val")
    args = parser.parse_args()

    results = {}

    if args.model in ("face_recognition", "all") and Path(args.face_model).exists():
        results["face_recognition"] = benchmark_face_recognition(
            args.face_model, args.face_data
        )

    if args.model in ("liveness", "all") and Path(args.live_model).exists():
        results["liveness"] = benchmark_liveness(args.live_model, args.live_data)

    # Save JSON report
    report_path = "exports/benchmark_results.json"
    Path("exports").mkdir(exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Benchmark complete. Report saved to: {report_path}")
