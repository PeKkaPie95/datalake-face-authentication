#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
#  Datalake Face Auth — Complete ML Pipeline
#  Run from the ml/ directory:  bash run_pipeline.sh
# ─────────────────────────────────────────────────────────────

set -e   # stop on any error

echo ""
echo "════════════════════════════════════════════════"
echo "  Datalake Face Auth — ML Pipeline"
echo "════════════════════════════════════════════════"
echo ""

# ── Step 0: Environment check ─────────────────────
echo "[ 0/5 ] Checking environment..."
python setup_check.py

# ── Step 1: Install dependencies ─────────────────
echo ""
echo "[ 1/5 ] Installing Python dependencies..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 -q
pip install -r requirements.txt -q
echo "  Dependencies installed ✓"

# ── Step 2: Train face recognition model ─────────
echo ""
echo "[ 2/5 ] Training face recognition model..."
echo "  (This takes ~4-6 hours on RTX 3060. Press Ctrl+C to skip if you"
echo "   want to test the export pipeline with untrained weights first.)"
echo ""

if [ -d "datasets/face_recognition/train" ]; then
    cd training/face_recognition
    python train.py --epochs 30
    cd ../..
    echo "  Face recognition training complete ✓"
else
    echo "  SKIP: datasets/face_recognition/train not found."
    echo "  See README_DATASETS.md for download instructions."
    echo "  Continuing with random weights for pipeline testing..."
fi

# ── Step 3: Train liveness model ─────────────────
echo ""
echo "[ 3/5 ] Training liveness detection model..."
echo "  (This takes ~1-2 hours on RTX 3060.)"
echo ""

if [ -d "datasets/liveness/train" ]; then
    cd training/liveness_model
    python train.py --epochs 25
    cd ../..
    echo "  Liveness training complete ✓"
else
    echo "  SKIP: datasets/liveness/train not found."
    echo "  Continuing with random weights..."
fi

# ── Step 4: Export to TFLite (Android) ───────────
echo ""
echo "[ 4/5 ] Exporting to TFLite INT8..."
cd optimization
python export_tflite.py --model all
cd ..
echo "  TFLite export complete ✓"
echo "  Files in: exports/tflite/"
ls exports/tflite/ 2>/dev/null || true

# ── Step 4b: Export to CoreML (iOS) ─────────────
echo ""
echo "  Exporting to CoreML (.mlpackage for iOS)..."
cd optimization
python export_coreml.py
cd ..
echo "  CoreML export complete ✓"
echo "  Files in: exports/coreml/"
ls exports/coreml/ 2>/dev/null || true

# ── Step 5: Benchmark ─────────────────────────────
echo ""
echo "[ 5/5 ] Running benchmarks..."
cd optimization
python benchmark.py --model all
cd ..
echo "  Benchmark complete ✓"
echo "  Report: exports/benchmark_results.json"

# ── Summary ───────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════"
echo "  Pipeline complete! Next steps:"
echo ""
echo "  1. Copy TFLite models to Android:"
echo "     cp exports/tflite/*.tflite \\"
echo "       ../android/app/src/main/assets/models/"
echo ""
echo "  2. Copy CoreML models to iOS:"
echo "     cp -r exports/coreml/*.mlpackage \\"
echo "       ../ios/Models/"
echo ""
echo "  3. Start React Native app:"
echo "     cd .. && npx react-native run-android"
echo "════════════════════════════════════════════════"
