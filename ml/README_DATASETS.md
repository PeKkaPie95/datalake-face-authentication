# Dataset Setup Guide

Two datasets are needed. Both are free for research.

---

## 1. Face Recognition — VGGFace2 (recommended)

**Size**: ~36 GB  |  **Identities**: 9,131  |  **Images**: 3.3 million

### Download
1. Register at: https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/
2. Download `vggface2_train.tar.gz` and `vggface2_test.tar.gz`
3. Extract into:

```
ml/datasets/face_recognition/
  train/   ← from vggface2_train/
  val/     ← from vggface2_test/  (use ~200 identities for speed)
```

### Smaller alternative (if storage is tight)
**MS-Celeb-1M cleaned subset** (~5 GB, 100k identities):
- https://github.com/EB-Dodo/C-MS-Celeb

### For Indian demographics fine-tuning
**IndianFaceDB** (~500 MB):
- Request at: https://iab-rubric.org/index.php/face-database

---

## 2. Liveness Detection — CASIA-SURF

**Size**: ~2 GB  |  **Videos**: 21,000 (real + spoof)

### Download
1. Register at: https://sites.google.com/view/face-anti-spoofing-challenge
2. Download `CASIA-SURF.zip`
3. Extract frames using the helper script below, then place into:

```
ml/datasets/liveness/
  train/
    real/    (genuine face frames)
    spoof/   (printed photo / screen replay / 3D mask frames)
  val/
    real/
    spoof/
```

### Extract frames from CASIA-SURF videos
```bash
python tools/extract_casia_frames.py \
  --video_dir path/to/CASIA-SURF/videos \
  --output_dir ml/datasets/liveness \
  --fps 5
```

### Free alternative with no registration
**LCC-FASD** (~800 MB):
- https://csit.am/2019/resources/
- Already organized as real/spoof folders — just copy in

---

## Minimum viable dataset (for quick testing)

If you just want to test the pipeline runs correctly before getting the full datasets:

```bash
# Creates a tiny synthetic dataset (100 people, 10 images each)
python tools/create_dummy_dataset.py
```

This won't produce a useful model but confirms all scripts run end-to-end.

---

## Folder structure summary

```
ml/
  datasets/
    face_recognition/
      train/
        n000001/          ← VGGFace2 identity folder naming
          0001_01.jpg
          0001_02.jpg
          ...
        n000002/
      val/
        n000001/
        n000002/
    liveness/
      train/
        real/
          real_001.jpg
        spoof/
          spoof_001.jpg
      val/
        real/
        spoof/
```
