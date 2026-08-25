"""
Run this FIRST to confirm your environment is ready.
  python setup_check.py
"""
import sys

def check():
    print("=" * 55)
    print("  Datalake Face Auth — Environment Check")
    print("=" * 55)

    # Python
    py = sys.version_info
    ok = py.major == 3 and py.minor >= 10
    print(f"  Python {py.major}.{py.minor}.{py.micro}  {'✓' if ok else '✗ (need 3.10+)'}")

    # PyTorch + CUDA
    try:
        import torch
        cuda = torch.cuda.is_available()
        name = torch.cuda.get_device_name(0) if cuda else "—"
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9 if cuda else 0
        print(f"  PyTorch {torch.__version__}  {'✓' if cuda else '✗ CUDA not found'}")
        if cuda:
            print(f"  GPU: {name}  ({vram:.1f} GB VRAM)")
            print(f"  CUDA: {torch.version.cuda}")
    except ImportError:
        print("  PyTorch  ✗ not installed — run: pip install -r requirements.txt")
        return

    # TensorFlow
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        print(f"  TensorFlow {tf.__version__}  {'✓' if gpus else '⚠ (CPU-only, GPU optional for TF)'}")
    except ImportError:
        print("  TensorFlow  ✗ not installed")

    # OpenCV
    try:
        import cv2
        print(f"  OpenCV {cv2.__version__}  ✓")
    except ImportError:
        print("  OpenCV  ✗ not installed")

    # facenet-pytorch
    try:
        from facenet_pytorch import MTCNN
        print("  facenet-pytorch  ✓")
    except ImportError:
        print("  facenet-pytorch  ✗ not installed")

    # albumentations
    try:
        import albumentations
        print(f"  albumentations {albumentations.__version__}  ✓")
    except ImportError:
        print("  albumentations  ✗ not installed")

    print("=" * 55)
    print()
    print("  Dataset folder structure expected:")
    print()
    print("  ml/datasets/")
    print("    face_recognition/")
    print("      train/")
    print("        person_001/  (min 5 images per person)")
    print("          img001.jpg")
    print("      val/")
    print("        person_001/")
    print("    liveness/")
    print("      train/")
    print("        real/        (genuine face photos)")
    print("        spoof/       (printed/screen/mask photos)")
    print("      val/")
    print("        real/")
    print("        spoof/")
    print()
    print("  See README_DATASETS.md for download links.")
    print("=" * 55)

if __name__ == "__main__":
    check()
