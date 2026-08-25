# Datalake Face Auth - Offline Facial Recognition and Liveness Detection

An offline-first facial recognition and liveness detection authentication system for React Native. This project is built specifically to address authentication and attendance tracking for field personnel operating in zero-network environments.

---

## 1. System Architecture

The application runs entirely on-device to perform face detection, anti-spoofing verification, and identity matching without calling external cloud APIs.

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
     │  Liveness Detection   │  (Quantized MobileNetV2 - 3.5 MB)
     │  (Anti-Spoofing Check)│  - Prints, Screen Replays, 3D Masks
     └───────────┬───────────┘
                 │ Real Face Confirmed
                 ▼
     ┌───────────────────────┐
     │   Face Recognition    │  (Quantized MobileFaceNet - 5.3 MB)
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

The system components are divided into three core layers:
1. **Native C++/Kotlin Layer:** Loads the TensorFlow Lite models, processes image tensors, and runs the inference loops.
2. **React Native Bridge Layer:** Exposes the native inference functions to the JavaScript runtime using custom native modules.
3. **Application Layer:** Manages user enrollment, local SQLite storage, camera permissions, network status monitoring, and backend synchronization.

---

## 2. Codebase Structure

### React Native Application Code (JavaScript/TypeScript)
- `src/App.tsx`: Bootstraps the application, configures the Redux store, and initializes navigation.
- `src/native/ModelLoader.ts`: Interacts with the native side to load model files into memory at startup.
- `src/native/FaceRecognitionBridge.ts`: Calls the native module for facial embedding extraction.
- `src/native/LivenessDetectionBridge.ts`: Calls the native module to run anti-spoofing checks.
- `src/screens/EnrollmentScreen.tsx`: Interface to capture, extract, and register a user's face embedding.
- `src/screens/AuthenticationScreen.tsx`: Interface to check liveness and match against enrolled users.
- `src/screens/LivenessCheckScreen.tsx`: Camera frame processor wrapper verifying user authenticity.
- `src/screens/SyncStatusScreen.tsx`: Offline queue manager showing pending records and sync status.
- `src/storage/database.ts`: Handles SQLite database initialization and configuration.
- `src/storage/AttendanceStore.ts`: Manages writing and retrieving local attendance records.
- `src/storage/FaceEmbeddingStore.ts`: Manages storing and querying enrolled face embeddings.
- `src/store/`: Redux slices managing authentication state, network state, and sync status.

### Machine Learning and Training Code (Python)
- `ml/download_datasets.py`: Utility to fetch CASIA-WebFace, LCC-FASD, and NUAA datasets.
- `ml/prepare_datasets.py`: Preprocesses raw datasets by cropping and aligning faces.
- `ml/training/face_recognition/model.py`: MobileFaceNet architecture definition.
- `ml/training/face_recognition/teacher_model.py`: IResNet-50 teacher model architecture.
- `ml/training/face_recognition/loss.py`: ArcFace loss implementation.
- `ml/training/face_recognition/distill.py`: Relational knowledge distillation pipeline.
- `ml/training/face_recognition/evaluate_lfw.py`: Evaluates student accuracy on the Labeled Faces in the Wild (LFW) dataset.
- `ml/training/liveness_model/model_liveness.py`: MobileNetV2 anti-spoofing model architecture.
- `ml/training/liveness_model/train_liveness.py`: Anti-spoofing classifier training loop.
- `ml/optimization/export_tflite.py`: Performs post-training INT8 quantization and exports TFLite models.

---

## 3. Deep Learning Training Pipeline

The machine learning architecture is designed to minimize latency and memory usage on mobile devices while preserving high classification accuracy.

### Face Recognition Pipeline
1. **Stage 1 (Teacher Training):** We train an IResNet-50 teacher model using the ArcFace loss function on the CASIA-WebFace dataset. ArcFace applies an additive angular margin penalty ($m = 0.5$) to maximize geodesic distance between class centroids on the hypersphere.
   
   $$\mathcal{L}_{\text{ArcFace}} = -\frac{1}{N}\sum_{i=1}^{N}\log\frac{e^{s(\cos(\theta_{y_i} + m))}}{e^{s(\cos(\theta_{y_i} + m))} + \sum_{j\neq y_i}e^{s\cos\theta_j}}$$

2. **Stage 2 (Student Distillation):** We distill the knowledge from the heavy teacher model into a lightweight MobileFaceNet student model (1.13 million parameters). We use a combination of feature map alignment (Mean Squared Error between embedding layers) and Relational Knowledge Distillation (RKD) loss to transfer relational structures of representations from the teacher.
3. **Stage 3 (Quantization):** The distilled float32 model is converted to INT8 format using Post-Training Quantization (PTQ) with representative datasets. This reduces model size from 21.2 MB to 5.3 MB.

### Liveness Detection Pipeline
1. **Model Selection:** MobileNetV2 (width multiplier = 1.0) is utilized for on-device liveness classification.
2. **Training Objective:** The model is trained to classify frames into "Real" or "Spoof" using Focal Loss ($\gamma = 2.0$) to mitigate the impact of class imbalance during dataset compilation.
3. **Dataset Composition:** The training dataset combines NUAA and LCC-FASD datasets, supplemented with custom augmented data simulating print attacks (flat surface, paper texture noise), screen replay attacks (flicker artifacts, moiré patterns, screen edge glares), and 3D mask spoofs.
4. **Quantization:** The resulting model is quantized to INT8, resulting in a 3.5 MB footprint.

---

## 4. Local Database Schema and Synchronization

### SQLite Schema
The local SQLite database initialized in `src/storage/database.ts` maintains two tables:

1. **`face_embeddings`**
   - `userId` (TEXT, PRIMARY KEY): The unique identifier of the enrolled user.
   - `userName` (TEXT): The name of the user.
   - `embedding` (BLOB): The 512-dimension float vector serialized into binary.

2. **`attendances`**
   - `id` (TEXT, PRIMARY KEY): Unique transaction ID.
   - `userId` (TEXT): Associated user ID.
   - `userName` (TEXT): Associated user name.
   - `timestamp` (INTEGER): Epoch time in milliseconds.
   - `similarity` (REAL): Similarity score achieved during matching.
   - `isSynced` (INTEGER): Sync flag (0 = Pending, 1 = Synced).

### Sync and Purge Flow
- **Connectivity Detection:** The application monitors network status using `@react-native-community/netinfo`.
- **Sync Trigger:** When a connection is restored, the `useSyncManager` hook fetches all records where `isSynced = 0`.
- **HTTP Payload:** The records are batched into a JSON payload and transmitted to the synchronization endpoint:
  ```json
  {
    "records": [
      {
        "id": "uuid-v4-string",
        "userId": "usr-9281",
        "userName": "John Doe",
        "timestamp": 1782285413000,
        "similarity": 0.892
      }
    ]
  }
  ```
- **Purge Step:** Upon receiving a `200 OK` confirmation response from the server, the application marks the local records as synced and immediately deletes them from the `attendances` table to safeguard user privacy.

---

## 5. Build and Troubleshooting Notes

### Upgrading to React Native 0.85.3 (New Architecture)
Integrating native C++ modules under React Native 0.85.3 requires resolving version-specific compiler blockers:

1. **React Native C++ Code Patch:**
   Modified `node_modules/react-native/ReactCommon/react/renderer/core/graphicsConversions.h` to replace C++20 `std::format` with `std::snprintf` formatting to resolve NDK r26 compilation errors.
2. **Reanimated C++ Template Patch:**
   Patched template methods in `TransformOperationInterpolator` to keep implementation declarations inline within the header file, bypassing NDK strict redeclaration compiler checks.
3. **React Native Screens C++ Patch:**
   Under React Native 0.85 Fabric, `ShadowViewMutation` does not contain `parentShadowView`. We modified `node_modules/react-native-screens/cpp/RNSScreenRemovalListener.cpp` to verify child removal directly:
   ```cpp
   if (mutation.type == ShadowViewMutation::Type::Remove &&
       mutation.oldChildShadowView.componentName != nullptr &&
       strcmp(mutation.oldChildShadowView.componentName, "RNSScreen") == 0) {
     listenerFunction_(mutation.oldChildShadowView.tag);
   }
   ```
4. **React Native Screens Kotlin Patch:**
   Replaced the deprecated `ChoreographerCompat` reference in `ScreenContainer.kt` with standard `android.view.Choreographer` calls.

### Build Cache and Packaging
If you experience caching issues or OneDrive file locks during the package phase, clear the build caches before launching compilation:
```powershell
# Run from project root
cd android
.\gradlew clean
.\gradlew installDebug
```

---

## 6. How to Deploy the Mock Sync Server

A lightweight Node.js synchronization server is included in the project root to facilitate local testing of the offline sync workflow.

1. **Launch the Server:**
   ```bash
   node server.js
   ```
   The server listens on `http://0.0.0.0:3000`.
2. **Update App Configuration:**
   Set the API endpoint inside `src/config/constants.ts` to point to the wireless LAN IP address of your host machine (e.g., `http://172.23.37.231:3000/attendance/sync`).
3. **Monitor Output:**
   When logs are synchronized, the server console will display details about the received transactions, including user ID, name, timestamp, and matching similarity score.
