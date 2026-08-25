#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
#  Datalake Face Auth — BEST MODEL Pipeline (Knowledge Distillation)
#
#  Run from the ml/ directory:
#      bash run_pipeline_best.sh
#
#  Total time estimate:
#      RTX 3060 : ~17–22 hours
#      RTX 2060 : ~23–28 hours
#
#  Stages:
#      1. Install dependencies
#      2. Train IR-100 teacher      (~8–10 hrs)
#      3. Distil → MobileFaceNet   (~6–8 hrs)
#      4. Train liveness model      (~2–3 hrs)
#      5. Evaluate on LFW
#      6. Export TFLite + CoreML
#      7. Benchmark
# ─────────────────────────────────────────────────────────────────────────────

set -e   # stop on any error

echo ""
echo "══════════════════════════════════════════════════════"
echo "  Datalake Face Auth — Best Model Pipeline"
echo "  Estimated total time: 17–22 hrs (RTX 3060)"
echo "══════════════════════════════════════════════════════"
echo ""

# ── Confirm datasets are in place ─────────────────────────────────────────────
if [ ! -d "datasets/face_recognition/train" ] || [ -z "$(ls -A datasets/face_recognition/train 2>/dev/null)" ]; then
    echo "ERROR: datasets/face_recognition/train/ is empty."
    echo "See README_DATASETS.md for download instructions."
    exit 1
fi

if [ ! -d "datasets/liveness/train/real" ] || [ -z "$(ls -A datasets/liveness/train/real 2>/dev/null)" ]; then
    echo "ERROR: datasets/liveness/train/real/ is empty."
    echo "See README_DATASETS.md for download instructions."
    exit 1
fi

echo "  Datasets found ✓"

# ── Step 1: Install dependencies ──────────────────────────────────────────────
echo ""
echo "[ 1/7 ] Installing dependencies..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 -q
pip install -r requirements.txt -q
echo "  Done ✓"

# ── Step 2: Environment check ─────────────────────────────────────────────────
echo ""
echo "[ 2/7 ] Checking environment..."
python setup_check.py

# ── Step 3: Train IR-100 teacher ──────────────────────────────────────────────
echo ""
echo "[ 3/7 ] Training IR-100 teacher model..."
echo "  Expected time: ~8–10 hrs on RTX 3060"
echo "  Logs: logs/teacher/  |  TensorBoard: tensorboard --logdir logs/teacher"
echo ""

mkdir -p checkpoints/teacher logs/teacher

cd training/face_recognition

# Use ir50 if you want to save ~3 hrs — still produces great results
# Change --teacher ir100 to --teacher ir50 for faster training
python train_teacher.py --teacher ir100 --epochs 30 --batch_size 32

echo ""
echo "  Teacher training complete ✓"
echo "  Best checkpoint: checkpoints/teacher/best.pth"
cd ../..

# ── Step 4: Knowledge distillation → MobileFaceNet ───────────────────────────
echo ""
echo "[ 4/7 ] Distilling IR-100 → MobileFaceNet..."
echo "  Expected time: ~6–8 hrs on RTX 3060"
echo "  Logs: logs/distillation/"
echo ""

mkdir -p checkpoints/face_recognition logs/distillation

cd training/face_recognition
python distill.py --epochs 50 --batch_size 64
echo ""
echo "  Distillation complete ✓"
echo "  Best checkpoint: checkpoints/face_recognition/best.pth"
cd ../..

# ── Step 5: Train liveness model ──────────────────────────────────────────────
echo ""
echo "[ 5/7 ] Training liveness detection model..."
echo "  Expected time: ~2–3 hrs on RTX 3060"
echo "  Logs: logs/liveness/"
echo ""

mkdir -p checkpoints/liveness logs/liveness

cd training/liveness_model
python train.py --epochs 50 --batch_size 128
echo ""
echo "  Liveness training complete ✓"
echo "  Best checkpoint: checkpoints/liveness/best.pth"
cd ../..

# ── Step 6: Evaluate on LFW ───────────────────────────────────────────────────
echo ""
echo "[ 6/7 ] Evaluating on LFW benchmark..."

if [ -f "datasets/lfw/pairs.txt" ]; then
    cd training/face_recognition
    python evaluate_lfw.py \
        --checkpoint ../../checkpoints/face_recognition/best.pth \
        --lfw_dir ../../datasets/lfw \
        --pairs ../../datasets/lfw/pairs.txt
    cd ../..
    echo "  LFW evaluation complete ✓"
    echo "  Results: exports/lfw_results.json"
else
    echo "  SKIP: datasets/lfw/pairs.txt not found."
    echo "  Download LFW from http://vis-www.cs.umass.edu/lfw/"
    echo "  and pairs.txt from http://vis-www.cs.umass.edu/lfw/pairs.txt"
fi

# ── Step 7: Export to TFLite + CoreML ────────────────────────────────────────
echo ""
echo "[ 7/7 ] Exporting models..."
mkdir -p exports/tflite exports/coreml exports/onnx

cd optimization

echo "  Exporting to TFLite (Android)..."
python export_tflite.py \
    --model all \
    --face_ckpt ../checkpoints/face_recognition/best.pth \
    --live_ckpt ../checkpoints/liveness/best.pth
echo "  TFLite done ✓  →  exports/tflite/"

echo ""
echo "  Exporting to CoreML (iOS)..."
python export_coreml.py
echo "  CoreML done ✓  →  exports/coreml/"

echo ""
echo "  Running benchmark..."
python benchmark.py \
    --model all \
    --face_data ../datasets/face_recognition/val \
    --live_data ../datasets/liveness/val
echo "  Benchmark done ✓  →  exports/benchmark_results.json"

cd ..

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "══════════════════════════════════════════════════════"
echo "  Pipeline complete!"
echo ""
echo "  Model files:"
echo "    exports/tflite/mobilefacenet_int8.tflite   (~5.3 MB)"
echo "    exports/tflite/liveness_v2_int8.tflite     (~3.2 MB)"
echo "    exports/coreml/MobileFaceNet.mlpackage"
echo "    exports/coreml/LivenessV2.mlpackage"
echo ""
echo "  Reports:"
echo "    exports/lfw_results.json"
echo "    exports/benchmark_results.json"
echo ""
echo "  Next — copy models to React Native project:"
echo ""
echo "    cp exports/tflite/*.tflite \\"
echo "      ../android/app/src/main/assets/models/"
echo ""
echo "    cp -r exports/coreml/*.mlpackage \\"
echo "      ../ios/Models/"
echo "══════════════════════════════════════════════════════"
