# Cognisense — 68-Point Facial Landmark Model Setup

Because `shape_predictor_68_face_landmarks.dat` is ~`95.1 MiB` (`99,693,937` bytes) and exceeds Git's recommended repository size while carrying dataset-specific licensing terms, it is **excluded from Git tracking** via `.gitignore` and is not redistributed in this repository.

---

## 1. Required File & Expected Location

Place the uncompressed `.dat` model file directly in the project root directory:

```text
Cognisense/
├── demo.py
├── haarcascade_frontalface_default.xml
├── shape_predictor_68_face_landmarks.dat   <-- place here
└── ...
```

`LandmarkConfig` (`cognisense/landmarks.py`) resolves `shape_predictor_68_face_landmarks.dat` relative to the repository root (`BASE_DIR`) via `resolve_landmark_model_path()`.

### Integrity Check (Expected File Details)
- **Filename:** `shape_predictor_68_face_landmarks.dat`
- **Size:** `99,693,937` bytes
- **SHA-256:** `FBDC2CB80EB9AA7A758672CBFDDA32BA6300EFE9B6E6C7A299FF7E736B11B92F`

---

## 2. Obtaining the Model for a Fresh Clone

1. Download the official compressed predictor (`shape_predictor_68_face_landmarks.dat.bz2`) from the upstream `dlib-models` repository maintained by Davis E. King:
   - https://github.com/davisking/dlib-models
2. Decompress the `.bz2` archive so the resulting file is named `shape_predictor_68_face_landmarks.dat`.
3. Move `shape_predictor_68_face_landmarks.dat` into the `Cognisense/` project root.
4. Verify the file checksum in PowerShell:
   ```powershell
   Get-FileHash .\shape_predictor_68_face_landmarks.dat -Algorithm SHA256
   ```
   Confirm the hash matches `FBDC2CB80EB9AA7A758672CBFDDA32BA6300EFE9B6E6C7A299FF7E736B11B92F`.

---

## 3. Licensing Considerations

- The `dlib` library itself is licensed under the **Boost Software License**.
- However, `shape_predictor_68_face_landmarks.dat` was trained on the **iBUG 300-W** facial landmark dataset, whose dataset license restricts use to **academic/research and non-commercial purposes** (the dataset excludes commercial use without separate permission from the dataset authors).
- Always review the upstream license notice in `davisking/dlib-models` and the iBUG 300-W terms before redistributing or deploying the model outside academic/mini-project demonstrations.
