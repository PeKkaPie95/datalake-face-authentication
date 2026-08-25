# Datalake Face Auth: Offline Facial Recognition & Liveness Detection

An offline-first facial recognition and liveness detection authentication system for React Native. This project is built specifically to address authentication and attendance tracking for field personnel operating in zero-network environments.

---

## 📸 Overview & Architecture

The system operates 100% on-device using highly optimized, quantized TensorFlow Lite models to verify user identities and prevent spoofing attacks.

```
       [Camera Frame Input]
                 │
                 ▼
     ┌───────────────────────┐
     │   Face Detection      │  (BlazeFace - On-Device Android/iOS)
     └───────────┬───────────┘
                 │ Face Crop
                 ▼
     ┌───────────────────────┐
     │  Liveness Detection   │  (Quantized MobileNetV2 - ~3.5 MB)
     │  (Anti-Spoofing Check)│  - Prints, Screen Replays, 3D Masks
     └───────────┬───────────┘
                 │ Real Face Confirmed
                 ▼
     ┌───────────────────────┐
     │   Face Recognition    │  (Quantized MobileFaceNet - ~5.3 MB)
     │  (Identity Matching)  │  - Cosine similarity matching (512-d)
     └───────────┬───────────┘
                 │ Verification Status
                 ▼
     ┌───────────────────────┐
     │  SQLite Offline Queue │  (Local Database Store)
     └───────────┬───────────┘
                 │ Connection Restored
                 ▼
     ┌───────────────────────┐
     │   Mock Server Sync    │  (Sync payload to endpoint & purge local)
     └───────────────────────┘
```

---

## ✨ Features

- **100% Offline Authentication:** Complete verification runs on-device without cloud network latency or costs.
- **Deep Learning Anti-Spoofing:** Built-in liveness classifier detects print attacks, digital screen replays, and 3D mask spoofs.
- **Lightweight Deep Models:** High-accuracy models distilled and quantized to INT8 format (under 9 MB total memory footprint).
- **Sub-200ms Latency:** High-performance native C++ execution loop optimized for mobile devices.
- **Offline-First Database:** Transactions are saved locally in SQLite and synchronized automatically once network connection is restored.
- **React Native New Architecture:** Patched C++ and Kotlin native bindings to support React Native 0.85 Fabric and Bridgeless runtime.

---

## ⚙️ Model Pipeline & Training Specs

The machine learning models are trained via a multi-stage pipeline:

### 1. Face Recognition Teacher Model (IR-50 + ArcFace)
- **Architecture:** IResNet-50 with Squeeze-Excitation blocks.
- **Loss Function:** ArcFace ($margin=0.5$, $scale=64$) for maximum inter-class margin.
- **Dataset:** CASIA-WebFace (490k images, 10,572 identities).
- **Result:** ~99.6% LFW accuracy (teacher weights are frozen and used only for distillation).

### 2. Face Recognition Student Model (MobileFaceNet)
- **Architecture:** MobileFaceNet (1.13M parameters).
- **Distillation:** Mean Squared Error (MSE) feature alignment and Relational Knowledge Distillation (RKD) supervised by the IR-50 teacher.
- **Result:** ~97.8% LFW accuracy at a fraction of the computational cost.

### 3. Liveness Detection Classifier (MobileNetV2)
- **Architecture:** MobileNetV2 with Focal Loss ($\gamma=2.0$).
- **Dataset:** LCC-FASD + NUAA spoofing datasets augmented with simulated moiré patterns, screen glare, and print banding artifacts.
- **Result:** 99.8% classification accuracy, ACER = 0.0017, AUC = 1.000.

### 4. Quantization
- **Format:** INT8 post-training quantization via TensorFlow Lite.
- **Impact:** Decreases size by 4x (MobileFaceNet: 5.3 MB, Liveness: 3.5 MB) with less than 1% degradation in matching accuracy.

---

## 📊 Performance Benchmarks

| Metric | Project Requirement | Achieved Results |
|:---|:---:|:---:|
| **Face Recognition Accuracy** | > 95% | **97.8%** |
| **Liveness ACER** | < 0.05 | **0.0017** |
| **Liveness AUC** | > 0.95 | **1.000** |
| **Face Recognition Footprint** | < 20 MB | **5.3 MB** |
| **Liveness Model Footprint** | < 20 MB | **3.5 MB** |
| **Total Inference Latency** | < 1000 ms | **< 200 ms** (Oppo CPH2293) |

---

## 📁 Repository Structure

### 📱 React Native Core
- [`src/App.tsx`](./src/App.tsx): Application root and screen navigation container.
- [`src/native/ModelLoader.ts`](./src/native/ModelLoader.ts): Native module wrapper to load models into memory.
- [`src/native/FaceRecognitionBridge.ts`](./src/native/FaceRecognitionBridge.ts): JS interface to native Face Recognition TFLite module.
- [`src/native/LivenessDetectionBridge.ts`](./src/native/LivenessDetectionBridge.ts): JS interface to native Liveness Detection TFLite module.
- [`src/screens/EnrollmentScreen.tsx`](./src/screens/EnrollmentScreen.tsx): UI to register and save user face embeddings.
- [`src/screens/AuthenticationScreen.tsx`](./src/screens/AuthenticationScreen.tsx): UI to run liveness check and face verification.
- [`src/screens/LivenessCheckScreen.tsx`](./src/screens/LivenessCheckScreen.tsx): Camera wrapper interface conducting the anti-spoofing step.
- [`src/screens/SyncStatusScreen.tsx`](./src/screens/SyncStatusScreen.tsx): Offline queue viewer and sync manager panel.

### 🧠 Machine Learning Codebase
- [`ml/download_datasets.py`](./ml/download_datasets.py): Downloads LCC-FASD, NUAA, and CASIA-WebFace.
- [`ml/prepare_datasets.py`](./ml/prepare_datasets.py): Align faces and prepare datasets for training.
- [`ml/training/face_recognition/distill.py`](./ml/training/face_recognition/distill.py): Distillation script from IR-50 to MobileFaceNet.
- [`ml/training/liveness_model/train_liveness.py`](./ml/training/liveness_model/train_liveness.py): MobileNetV2 anti-spoofing trainer.
- [`ml/optimization/export_tflite.py`](./ml/optimization/export_tflite.py): INT8 Post-Training Quantization pipeline.
- [`ml/requirements.txt`](./ml/requirements.txt): Python dependency configurations.

---

## 🚀 Running the Machine Learning Pipeline

1. **Environment Setup:**
   ```bash
   conda create -n faceauth python=3.10
   conda activate faceauth
   cd ml
   pip install -r requirements.txt
   ```

2. **Download & Process Datasets:**
   ```bash
   python download_datasets.py
   python prepare_datasets.py
   ```

3. **Train & Distill Models:**
   ```bash
   # Train ArcFace teacher model
   python training/face_recognition/train_teacher.py --batch_size 16 --epochs 15
   
   # Distill teacher features to MobileFaceNet student
   python training/face_recognition/distill.py --batch_size 32 --epochs 50
   
   # Train liveness classifier
   python training/liveness_model/train_liveness.py --batch_size 64 --epochs 25
   ```

4. **Quantize & Export to TFLite:**
   ```bash
   python optimization/export_tflite.py --model all
   ```

---

## 🛠️ Building the Mobile Application

### Model Placement
Place the exported TFLite models in the assets directory:
- **Android:** `android/app/src/main/assets/models/`
  - `mobilefacenet_int8.tflite`
  - `liveness_v2_int8.tflite`

### Compilation & Installation (Android)
To run a clean build and install the debug APK onto your connected physical device:
```powershell
# Open terminal from project root
cd android
.\gradlew clean
.\gradlew installDebug
```

---

## 📡 Running the Mock Sync Server

To test the offline queue synchronization locally, run the included mock sync server on your host machine:

1. **Launch the Server:**
   ```bash
   # Start the HTTP server on port 3000
   node server.js
   ```
2. **Device Connection:**
   Ensure the mobile device and host machine are on the same Wi-Fi network. Update the server IP address in the application config to your local network address (e.g. `http://172.23.37.231:3000/attendance/sync`).
3. **Database Purge:**
   When you press "Sync Logs" in the app, the local SQLite records are dispatched to the server. The server logs the records, returns a successful response, and the app purges those records from the local SQLite database.

---

## 🔒 Security & Privacy Measures

- **Zero Face Images Stored:** The system processes the camera frames in transient memory. Raw face images are never written to disk or sent over the network.
- **Irreversible Mathematical Embeddings:** Only a 512-dimension floating-point vector (embedding) represents the user's face, which is stored securely on the device and cannot be reverse-engineered back to the original face image.
- **Encrypted Attendance Logs:** SQLite logs contain only basic metadata (`userId`, `userName`, `timestamp`, `similarity`) and are deleted immediately upon a successful host sync.
- **Transport Security:** Sync calls run over TLS/HTTPS with authorization token validation in production.

---

## 📜 License
Distributed under the MIT License. See [LICENSE](./LICENSE) for more information.
