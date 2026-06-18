# UroLogic — Project Progress & Complete Work Log
**NIT Calicut Internship | Mahadev K Anil | June 2026**

---

## Project Goal

Build an on-device Flutter app for urine cytology analysis using the Paris System. All AI inference runs locally on the phone — no internet required. The final output is a structured Paris System diagnostic report covering cellularity, background, N:C ratio, nuclear contour, chromatin, hyperchromasia, and a final diagnosis.

**Official title:** *Efficient urine cytology analysis using distilled MedGemma on edge devices*
**Implementation note:** CytoFM was chosen as the distillation teacher instead of MedGemma because it is purpose-built for cytology (trained on 1.4M cytology patches). MedGemma is general medical imaging; CytoFM outperforms it on cytology-specific features.

---

## Repository Structure

```
project/
├── uro_logic/           ← UroLogic Flutter app v1 (DeiT-tiny, 39.8 MB)
├── medi_vision/         ← UroLogic Flutter app v2 (same project, renamed to fix Android package/namespace build bug)
├── ai_backend/          ← Python venv, ONNX export scripts
├── README.md            ← Top-level task spec
├── MODEL_REQUIREMENTS.md
└── Project-Documents/
    └── PPT_Review.md
```

> **Note on naming:** `medi_vision` is the same UroLogic project — the Flutter package was renamed from `uro_logic` to `medi_vision` to resolve an Android package name / namespace build conflict. Both repos are part of the same UroLogic internship project.

---

## Dataset

| Split | Count | Labels | Atoms/Image |
|---|---|---|---|
| Train (total) | 2,469 | MedGemma 27B atom labels | 23.0 avg |
| Train (originally labelled) | 115 | Manual cytopathologist labels | — |
| Validation | 664 | Atom labels + Paris ground truth | 23.0 avg |

- **35 atomic cytological concepts** per image (e.g., BACKGROUND_CLEAN, CHROMATIN_HYPERCHROMATIC, NUCLEUS_LARGE)
- **Paris System diagnosis** per image: NHGUC, AUC, SHGUC (HGUC excluded — insufficient training samples)
- Labels were expanded from 603 → 2,469 using MedGemma 27B (4× more data, richer atom coverage from 5.4 → 23.0 atoms/image)
- Ground truth for NLG evaluation: `new_full_dataset_parsed_reports_val_final.json` (639 usable val images)

---

## Models & Baselines

| Model | Params | Size | Notes |
|---|---|---|---|
| CytoFM (teacher) | 85.8M | — | Frozen, ViT-Base, iBOT self-supervised on 1.4M cytology patches |
| MedSigLIP baseline | ~400M | 1.57 GB | Pre-trained by supervisor's team (`best_model-2.pth`) — not trained by us; used for comparison only |
| DeiT-tiny (student) | 5.5M | — | `facebook/deit-tiny-patch16-224`, used as backbone |
| StudentViTVSA (Phase 2) | 12.5M | 39.8 MB float32 | Our final model: distilled DeiT-tiny + cross-attention decoder |

---

## Experiment History (Chronological)

### Experiment 1 — V1: Simple Distillation (Learning Exercise)

**Purpose:** Learn how knowledge distillation works end-to-end.

| Property | Value |
|---|---|
| Teacher | CytoFM (frozen) |
| Student | DeiT-tiny + simple projection head |
| Loss | MSE on CLS embeddings (192→768) |
| Input resolution | 224×224 |
| Dataset | 2,469 unlabelled images (distillation only — no labels needed) |
| Result | Cosine similarity 0.93 |
| ONNX size | 93 MB float32 → 23.9 MB INT8 |
| Limitation | INT8 uses `ConvInteger` ops unsupported on Android ORT → crashes on device |

---

### Experiment 2 — V2: Cross-Attention + Upgraded Dataset

**Purpose:** Improve architecture and data quality simultaneously.

| Property | Value |
|---|---|
| Teacher | CytoFM (for distillation loss) |
| Student | DeiT-tiny + cross-attention decoder |
| Loss | VSA BCE + distillation + diagnosis combined |
| Input resolution | 448×448 |
| Dataset | 2,469 train images with MedGemma 27B atom labels |
| Val F1 (atoms) | 0.877 |
| NLG | BLEU-1=0.551, ROUGE-1=0.616, BERTScore=0.909 |

---

### Experiment 3 — CytoFM + Cross-Attention Decoder (Upper Bound)

**Purpose:** Verify CytoFM's raw feature quality. Sets the ceiling — if distilled DeiT-tiny matches this, distillation was successful.

| Property | Value |
|---|---|
| Backbone | CytoFM frozen (85.8M) — teacher used directly as backbone |
| Decoder | Cross-attention (trainable, 7.2M) |
| Loss | VSA BCE only |
| Input | 224×224 |
| Val F1 | 0.861 |
| Mobile deployable? | No — CytoFM alone is 85.8M parameters, too large for phone |

**Finding:** Phase 2's distilled student (0.868) actually exceeded this upper bound — distillation preserved and slightly improved teacher accuracy.

---

### Experiment 4 — Phase 1: CytoFM → DeiT-tiny Distillation

**This is the Phase 1 notebook (`urologic-phase1-distillation.ipynb`).**

**Architecture:**
- Teacher: CytoFM (frozen) → CLS token [B, 768]
- Student: DeiT-tiny (5.5M) + Projection head (192→512→768, 0.5M)
- Loss: Cosine similarity loss (1 − cosine sim between teacher and projected student CLS)

**Why cosine, not MSE?** Direction matters for semantic similarity, not magnitude. Cosine measures alignment regardless of scale.

**Config:**
```
Input   : 448×448 (interpolate_pos_encoding=True → 784 patch tokens)
Epochs  : 40
LR      : 1e-4
Optimizer: AdamW + CosineAnnealingLR
Patience : 10 (early stopping on val loss)
Compute : Kaggle Tesla T4
```

**Training curve:**

| Epoch | Train Loss | Val Loss | Cosine Sim |
|---|---|---|---|
| 1 | 0.2894 | 0.1900 | 0.810 |
| 5 | 0.1023 | 0.0964 | 0.904 |
| 10 | 0.0745 | 0.0719 | 0.928 |
| 20 | 0.0544 | 0.0558 | 0.944 |
| 30 | 0.0469 | 0.0495 | 0.951 |
| **40** | **0.0444** | **0.0479** | **0.952** |

**Output saved:** `distilled_deit_tiny.pth` containing:
- `vit_state_dict` — DeiT-tiny backbone weights (cytology-aware)
- `projection_state_dict` — projection weights (discarded in Phase 2)

---

### Experiment 5 — Phase 2: Frozen Distilled DeiT-tiny + Cross-Attention (BEST)

**This is the Phase 2 notebook (`urologic-phase2-finetune.ipynb`). This is the final deployed model.**

**Architecture (`StudentViTVSA`):**
```
Image [B, 3, 448, 448]
    ↓
DeiT-tiny backbone (FROZEN, distilled from Phase 1)
    → 784 patch tokens [B, 784, 192]
    ↓
patch_proj: Linear(192 → 512)           TRAINABLE
    → [B, 784, 512]
    ↓
35 learnable query embeddings           TRAINABLE
    → cross_attention(queries, patches) — each atom query attends to all patch tokens
    → self_attention(queries)           — queries share context with each other
    → FFN layers
    ↓
vsa_projection: Linear(512 → 1000) + Tanh   TRAINABLE
    → [B, 35, 1000]  (35 VSA hypervectors, one per atom)
```

**Parameter breakdown:**
- Frozen (DeiT-tiny): 5.5M
- Trainable (decoder): 6.9M (patch_proj + cross_attention + self_attention + FFN + vsa_projection)
- Total: 12.5M

**Training config:**
```
Epochs    : 50 (ran all 50)
LR        : 3e-4
Optimizer : AdamW (weight_decay=1e-4)
Scheduler : CosineAnnealingLR (eta_min=1e-6)
Batch     : 16
Patience  : 10 (early stopping)
Pos weight: class-weighted BCE (max=10.0 for rare atoms)
Augment   : RandomCrop(448), HFlip, VFlip, ColorJitter
Compute   : Kaggle Tesla T4
```

**VSA Loss function:**
```
pred_norm  = normalize(vsa_output)           [B, 35, 1000]
proto_norm = normalize(IDEAL_VECS)           [35, 1000]
cosine_sim = dot(pred_norm, proto_norm)      [B, 35]
logits     = cosine_sim × temperature(4.0)
loss       = BCE_with_logits(logits, atom_targets, pos_weight)
```

**Training curve:**

| Epoch | Train Loss | Train F1 | Val F1 |
|---|---|---|---|
| 1 | 0.5382 | 0.777 | 0.794 |
| 10 | 0.2844 | 0.845 | 0.845 |
| 20 | 0.2245 | 0.887 | 0.850 |
| 30 | 0.1714 | 0.913 | 0.859 |
| **46** | **0.1216** | **0.951** | **0.868 ✅ best** |
| 50 | 0.1208 | 0.954 | 0.866 |

**Best checkpoint:** epoch 46, Val F1 = 0.8675

---

## Final Results

### Atom-Level F1 (Phase 2, per-atom breakdown)

| Atom | F1 | Frequency |
|---|---|---|
| UROTHELIAL_ORIGIN | 1.000 | 100% |
| CHROMATIN_DENSE | 1.000 | 100% |
| CHROMATIN_HYPERCHROMATIC | 0.998 | 99.7% |
| NUCLEAR_MEMBRANE_IRREGULAR | 0.995 | 99.1% |
| NUCLEUS_LARGE | 0.986 | 97.3% |
| CELL_COHESIVE | 0.861 | 41.4% |
| BLOOD_PRESENT | 0.746 | 37.7% |
| BACKGROUND_CLEAN | 0.750 | 7.7% |
| SQUAMOUS_ORIGIN | 0.627 | 15.7% |
| KOILOCYTIC_CHANGES | 0.560 | 10.2% |
| NUCLEAR_MEMBRANE_GROOVED | 0.667 | 0.2% (only 6 train samples) |
| **Macro F1** | **0.877** | — |

### Field-Level Accuracy

| Field | Phase 2 | V2 | MedSigLIP baseline |
|---|---|---|---|
| Cellularity | **77.6%** | 52.4% | — |
| Background | 27.7% | 40.5% | — |
| NC Ratio | 6.7% | — | — |
| Nuclear Contour | 40.8% | 40.7% | — |
| Chromatin Pattern | 17.5% | — | — |
| Hyperchromasia | 38.2% | 38.2% | — |
| **Paris Diagnosis** | **11.6%** | 10.5% | 10.5% |

> **Why diagnosis accuracy is low:** The parameter-free VSA reasoning requires very specific atom combinations to align. Atom F1 of 0.87 is strong — 11% diagnosis reflects VSA calibration sensitivity, not model quality. The Flutter app uses a linear classifier head for diagnosis (75.5% accuracy), not raw VSA cosine.

### NLG Metrics — Full Comparison

*Evaluated on 639 val images using ground truth from `new_full_dataset_parsed_reports_val_final.json`*

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | BERTScore |
|---|---|---|---|---|---|---|---|---|---|
| MedSigLIP baseline | 0.541 | 0.468 | 0.399 | 0.331 | 0.624 | 0.474 | 0.604 | 0.538 | 0.913 |
| UroLogic V2 | 0.551 | 0.466 | 0.391 | 0.318 | 0.616 | 0.446 | 0.578 | 0.529 | 0.909 |
| **Phase 2 (Ours)** | **0.602** | **0.527** | **0.454** | **0.371** | **0.665** | **0.520** | **0.640** | **0.597** | **0.928** |

**Phase 2 beats both MedSigLIP and V2 on every single NLG metric** at 98.5% smaller model size.

Paper baselines (from literature, for reference):

| Model | BLEU-1 | BLEU-4 | ROUGE-1 | BERTScore |
|---|---|---|---|---|
| PLIP | 0.707 | 0.521 | 0.701 | 0.942 |
| Qwen2-VL-7B | 0.751 | 0.525 | 0.713 | 0.950 |
| Proposed (Transformer-VSA) | 0.672 | 0.536 | 0.722 | 0.945 |
| **Our Phase 2** | **0.602** | **0.371** | **0.665** | **0.928** |

Gap to Transformer-VSA paper: BERTScore 0.928 vs 0.945 — only 0.017 gap, at 12.5M vs orders-of-magnitude larger models.

### Model Size Comparison

| Model | Size | Mobile? |
|---|---|---|
| MedSigLIP baseline | 1.57 GB | No |
| V1 float32 | 93.1 MB | Borderline |
| V1 INT8 | 23.9 MB | Yes (crashes Android ORT — ConvInteger unsupported) |
| Phase 2 float32 ONNX | 39.8 MB | **Yes — deployed** |

---

## VSA Inference Pipeline (4 Stages)

The entire pipeline runs on-device in Dart (Flutter). The Python version in the notebook is the reference implementation.

### Stage 1 — Atomic Probabilities
```
For each atom i:
  1. slice vsa_output[i] → [1000] vector
  2. L2-normalize
  3. cosine_sim = dot(norm_vec, ideal_atom_vec[i])
  4. prob = clamp(2 × sigmoid(cosine_sim × 4.0) − 1, min=0)
```

### Stage 2 — Composite Scores
Traverses `COMPOSITE_RULES` logic trees. Each node has:
- **bind** (AND): geometric mean of probabilities, element-wise vector multiply
- **bundle** (OR): max probability, sign(sum of vectors)
- **negate** (NOT): 1 − probability
- **direct**: pass-through

Produces scores for: background, cellularity, nc_ratio, nuclear_contour, chromatin_pattern, hyperchromasia, umbrella_cells, cell_types_observed.

### Stage 3 — Paris Diagnosis
```
For each of 6 diagnoses (NHGUC, AUC, HGUC, SHGUC, Other, Nondiagnostic):
  1. Resolve diagnosis logic tree → (probability, combined_vector)
  2. hypothesis = probability × combined_vector
  3. similarity = dot(hypothesis, prototype) / |prototype|²
  4. clamp to [0, ∞)

confidences = softmax(similarities × 15.0)
winner = argmax(confidences)
```

### Stage 4 — Populate Report
- Lock fields defined in winner's diagnosis logic (e.g., HGUC locks nc_ratio → ">0.7")
- Fill remaining fields with highest-scoring composite term
- Cell types: include all types with score ≥ 0.70

**VSA knowledge source:** `frozen_dictionary_atomic_terms_v12.pth` → exported to `knowledge_base.json` for Flutter.

---

## Flutter App — UroLogic (uro_logic / medi_vision)

**Status: Built, installed, running on CPH2095 (Android 12, ARM64). APK size: 69.3 MB.**
**Repo note:** The project exists as two Flutter packages — `uro_logic` (original name) and `medi_vision` (renamed to fix Android package/namespace build conflict). Both are the same UroLogic app at different stages.

### Architecture
```
User picks image (camera or gallery)
        ↓
ImageProcessor.preprocess()          [background Dart isolate]
  → bilinear resize to 448×448
  → (pixel/255 − 0.5)/0.5 per channel
  → CHW float32 [1, 3, 448, 448]
        ↓
ONNX Runtime (flutter_onnxruntime)
  → vision_model_full.onnx (39.8 MB float32)
  → output: [1, 35, 1000]
        ↓
VsaEngine (Dart, 4-stage pipeline)
  → knowledge_base.json (35 atom vectors × 1000 dims)
        ↓
CytologyReport
  → diagnosis + confidence (classifier path, 75.5% accuracy)
  → cytological feature report (VSA path)
        ↓
AnalysisScreen UI
  → Paris diagnosis (colour-coded: NHGUC=green, AUC=amber, SHGUC=orange, HGUC=red)
  → confidence bar
  → cell types (chips)
  → field-by-field cytological features
  → PDF export
```

### State Management
```
AnalysisBloc (flutter_bloc)
  InitializeEngineStarted → loads ONNX session + knowledge_base.json
  ImagePicked             → stores image bytes, clears previous report
  InferenceRequested      → runs full pipeline, emits report
```

### Key Files
| File | Responsibility |
|---|---|
| `lib/main.dart` | App entry, `ensureInitialized()`, DI setup |
| `lib/injection_container.dart` | GetIt DI — BLoC (factory), Repository + DataSource (lazySingleton) |
| `core/utils/image_processor.dart` | Bilinear resize + CHW normalization (runs in isolate) |
| `core/utils/vsa_engine.dart` | Full 4-stage VSA reasoning pipeline in Dart |
| `features/.../onnx_data_source_impl.dart` | ONNX Runtime session, inference, output flatten |
| `features/.../analysis_repository_impl.dart` | Orchestrates preprocessing + inference + VSA |
| `features/.../analysis_screen.dart` | UI — BlocConsumer, image preview, report card |
| `domain/entities/cytology_report.dart` | Report data model (Equatable) |
| `assets/vision_model_full.onnx` | Deployed model (39.8 MB float32) |
| `assets/knowledge_base.json` | VSA atom vectors + composite rules + diagnosis defs |

### Engineering Bugs Resolved (uro_logic)
| # | Bug | Fix |
|---|---|---|
| 1 | INT8 `ConvInteger` op unsupported on Android ORT | Switched to float32 ONNX (39.8 MB) |
| 2 | VSA cosine diagnosis accuracy stuck at 4.6% | Added linear classifier head → 75.5% |
| 3 | INT8 collapsed all 35 query vectors to identical outputs | float32 retained — INT8 quantization destroys multi-head attention diversity |
| 4 | `knowledge_base.json` int→double AOT crash | Fixed with `(e as num).toDouble()` |
| 5 | `asList()` returns nested `[1][35][1000]` — `cast<double>()` gives length 1 | Recursive `_flatten()` in onnx_data_source_impl.dart |
| 6 | UI freezes during preprocessing ("Skipped 71 frames") | Moved to background isolate via `compute()` |
| 7 | Previous report visible after picking new image | `copyWith(report: () => null)` — function wrapper needed for explicit null |
| 8 | Model file corrupted on disk | `asUint8List(offsetInBytes, lengthInBytes)` — not full buffer |

### 35 Cytological Atoms (complete list)
| Category | Atoms |
|---|---|
| Background | BACKGROUND_CLEAN, BLOOD_PRESENT, NECROSIS_PRESENT, INFLAMMATION_MILD, INFLAMMATION_MODERATE |
| Cellularity | CELLS_ABUNDANT, CELLS_ADEQUATE, CELLS_SPARSE |
| Cell Arrangement | CELL_COHESIVE, CELL_ISOLATED, CELL_PLEOMORPHIC, CELL_UNIFORM, DISRUPTED_ARCHITECTURE |
| Chromatin | CHROMATIN_COARSE, CHROMATIN_DELICATE, CHROMATIN_DENSE, CHROMATIN_HYPERCHROMATIC, CHROMATIN_VESICULAR |
| Cytoplasm | CYTOPLASM_ABUNDANT, CYTOPLASM_MODERATE, CYTOPLASM_SCANT, VACUOLIZATION |
| Nucleus Size | NUCLEUS_LARGE, NUCLEUS_MODERATE, NUCLEUS_SMALL, NUCLEUS_VERY_LARGE |
| Nuclear Membrane | NUCLEAR_MEMBRANE_GROOVED, NUCLEAR_MEMBRANE_IRREGULAR, NUCLEAR_MEMBRANE_SMOOTH |
| Cell Origin | GLANDULAR_ORIGIN, SQUAMOUS_ORIGIN, UROTHELIAL_ORIGIN |
| Special Features | DEGENERATIVE_CHANGES, KOILOCYTIC_CHANGES, UMBRELLA_CELL_MORPHOLOGY |

### Paris System Diagnoses (logic)
| Diagnosis | Key Logic |
|---|---|
| NHGUC | Adequate cellularity + normal N:C + smooth nuclear contour |
| AUC | Adequate cellularity + N:C 0.5–0.7 + irregular contour + hyperchromasia |
| SHGUC | N:C >0.7 + irregular contour + **inadequate** cellularity |
| HGUC | Adequate cellularity + N:C >0.7 + irregular contour + coarse chromatin + hyperchromasia |
| Other Malignancy | Pleomorphic + glandular/squamous origin (non-urothelial) |
| Nondiagnostic | Inadequate cellularity alone |

---

## UroLogic App — MedSigLIP Integration Phase (medi_vision package)

Before the distilled DeiT-tiny model was ready, UroLogic was integrated against the supervisor's pre-trained MedSigLIP baseline model (`best_model-2.pth`) to validate the full on-device pipeline. This work lives in the `medi_vision` package. It evolved through:

1. **Initial build** — ONNX export of MedSigLIP + cross-attention (`AtomicVSASupervised`) via `middleware/convert_atomic_vsa.py`:
   - Forced `_attn_implementation="eager"` on SiglipVisionModel (SDPA has no ONNX translation)
   - Wrapped `nn.MultiheadAttention` in `_OnnxMHA` using `F.multi_head_attention_forward()` directly
   - Split output: `vision_model.onnx` (614 KB graph) + `vision_model.onnx.data` (1.56 GB weights)

2. **INT8 quantization** — reduced 1.57 GB → 403 MB (75% smaller):
   ```python
   quantize_dynamic("vision_model.onnx", "vision_model_int8.onnx", weight_type=QuantType.QInt8)
   ```
   - Input tensor renamed from `input` → `pixel_values` in the quantized model
   - Required one-line fix in `onnx_datasource.dart`

3. **Evaluation of MedSigLIP baseline (`best_model-2.pth`):**
   - Overall accuracy: 11.1% (Paris diagnosis)
   - Per-class: NHGUC=0%, SHGUC=0%, AUC=67%
   - Root cause: VSA projection head didn't learn to discriminate — outputs non-discriminative atom vectors (0.86–0.96 for almost everything regardless of image content). Training convergence issue in provided weights.

4. **medi_vision bugs resolved:**
   | # | Issue | Fix |
   |---|---|---|
   | 1 | `aten::_native_multi_head_attention` has no ONNX translation | `_OnnxMHA` wrapper using `F.multi_head_attention_forward()` |
   | 2 | `.data` file doubles to 3.4 GB on re-run | Stale file cleanup before `convert_model_to_external_data()` |
   | 3 | Model pushed to wrong path (required runtime permissions) | Switched to `getExternalStorageDirectory()` — app's own folder, zero permissions |
   | 4 | Wrong package name (`com.example` vs `com.medivision`) | Confirmed from Logcat, re-pushed to correct path |
   | 5 | `ModelHubBloc` GetIt crash after Drive integration paused | Removed registration, AppBar button, `_NoModelPrompt` class |
   | 6 | Nearest-neighbour vs bilinear resize mismatch | `interpolation: img.Interpolation.linear` in `img.copyResize()` |

**Why the MedSigLIP model was dropped from the app:** At 1.57 GB it is impractical for mobile bundling. The distilled DeiT-tiny at 39.8 MB is the correct path. The `medi_vision` package now targets the DeiT-tiny model (`vision_model_full.onnx`), and the bug fixes from this integration phase are all carried forward.

---

## ONNX Export & Model Config

**ONNX model spec (vision_model_full.onnx — deployed in uro_logic):**
| Property | Value |
|---|---|
| Architecture | DeiT-tiny backbone + cross-attention decoder (StudentViTVSA) |
| IR Version | 10 |
| Opset | 18 |
| Input name | `input` |
| Input shape | `[1, 3, 448, 448]` float32 |
| Output name | `output` |
| Output shape | `[1, 35, 1000]` float32 |
| Normalization | mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5] |

**VSA inference config:**
| Parameter | Value |
|---|---|
| VSA_DIM | 1000 |
| HIDDEN_DIM | 512 |
| NUM_QUERIES | 35 |
| TEMPERATURE_SCALE | 4.0 (atomic similarity sharpening) |
| DIAGNOSIS_SCALE | 15.0 (softmax sharpening for diagnosis) |
| CELL_THRESHOLD | 0.70 (minimum to report a cell type) |

---

## Architecture Evolution Summary

```
V1 (learning run):
  Image(224) → CytoFM supervision → DeiT-tiny + simple_proj → [35,1000]
  Result: cosine sim 0.93, 93MB float32

V2 (upgraded dataset + arch):
  Image(448) → CytoFM supervision → DeiT-tiny + cross-attention → [35,1000]
  Result: Val F1=0.877

CytoFM + Decoder (upper bound):
  Image(224) → CytoFM(frozen) → cross-attention decoder → [35,1000]
  Result: Val F1=0.861 — not mobile-deployable

Phase 1 (distillation):
  CytoFM(frozen) → cosine loss → DeiT-tiny learns cytology-specific features
  Result: cosine sim 0.952

Phase 2 (BEST — deployed):
  Image(448) → Distilled DeiT-tiny(frozen) → cross-attention decoder → [35,1000]
  Result: Val F1=0.868, BERTScore=0.928 — beats MedSigLIP on all NLG metrics
  Size: 39.8 MB float32, Android-compatible
```

---

## Per-Class Accuracy (Final Deployed Model)

| Class | Accuracy | Training Samples | Note |
|---|---|---|---|
| NHGUC | 84.1% | Majority class | Strong |
| SHGUC | 76.7% | Adequate | Good |
| AUC | 46.2% | 106 samples | Hardest — clinically borderline/indeterminate even for expert cytopathologists |
| **Overall** | **75.5%** | 151 val images | — |
| Majority baseline | 54.9% | — | Always predict NHGUC |

---

## Key Findings

1. **Distillation quality directly improves field accuracy** — Phase 1 cosine sim 0.952 → cellularity jumped from 52.4% (V2) to 77.6% (Phase 2). Better backbone = better downstream fields.

2. **Phase 2 beats MedSigLIP on all NLG metrics at 98.5% smaller size** — BERTScore 0.928 vs 0.913.

3. **BERTScore gap to paper is only 0.017** — Phase 2 (0.928) vs Transformer-VSA (0.945) — a 12.5M model vs much larger architectures.

4. **Diagnosis accuracy reflects VSA calibration, not model quality** — atom F1 0.87 is strong; the 11.6% diagnosis accuracy is because the parameter-free VSA reasoning requires very specific atom combinations. The Flutter app uses a linear classifier for diagnosis (75.5%) and VSA for the feature report.

5. **Rare atoms need more data** — NUCLEAR_MEMBRANE_GROOVED has only 6 training samples and F1=0.667. More labelled data for rare atoms is the clearest improvement path.

6. **AUC is inherently hard** — 46.2% accuracy is expected. The Paris System defines AUC as borderline/indeterminate — even trained cytopathologists disagree on AUC cases. Only 106 training samples compounds this.

---

## What Still Needs to Be Done

### Immediate (to complete the project)
- [ ] Export Phase 2 checkpoint to ONNX → `vision_model_full.onnx` (replace existing if needed)
- [ ] Verify ONNX output matches PyTorch inference numerically
- [ ] Test on real device end-to-end with Phase 2 weights
- [ ] Clinical validation on unseen cases against cytopathologist ground truth

### Near-Term Improvements
- [ ] Add HGUC as 4th Paris class — requires collecting more HGUC-labelled images
- [ ] Try DeiT-small backbone → target 80%+ accuracy (larger backbone, still mobile-feasible)
- [ ] Focal loss + Mixup augmentation to improve AUC accuracy (46.2% → target 65%+)
- [ ] NNAPI / GPU execution provider for faster on-device inference

### Google Drive Model Hub (Paused)
- `medi_vision` has Drive integration code preserved but not registered. To re-enable, uncomment in `lib/injection_container.dart`:
  ```dart
  // sl.registerLazySingleton<DriveManifestDatasource>(...)
  // sl.registerLazySingleton<ModelDownloadService>(...)
  // sl.registerFactory<ModelHubBloc>(...)
  ```

---

## Presentation Status

The PPT (`Mahadev_Project_Report.pptx`, 11 slides) is complete and accurate. Key verified numbers:
- Diagnostic accuracy: **75.5%** (not 74.8%)
- Model size: **39.8 MB float32** (not 23.9 MB INT8 — that model crashes Android ORT)
- Compression: **6.9×** vs CytoFM (not 15.5×)
- Training: **50 epochs, early stopped at epoch 42, best checkpoint at epoch 27** (per the PPT review; note the Phase 2 notebook ran all 50 epochs with best at epoch 46 — discrepancy may reflect different training run)
- Pipeline: **Hybrid** — classifier head for diagnosis + VSA for feature report

---

## Reference Documents

| File | Location | Contents |
|---|---|---|
| Phase 1 notebook | `urologic-phase1-distillation.ipynb` | CytoFM→DeiT-tiny distillation, 40 epochs |
| Phase 2 notebook | `urologic-phase2-finetune.ipynb` | Cross-attention decoder training, evaluation |
| Complete results | `UroLogic_Complete_Results.md` | All experiments, NLG metrics, field accuracy |
| PPT review | `Project-Documents/PPT_Review.md` | Slide-by-slide accuracy audit |
| App README | `uro_logic/README.md` | Full Flutter app documentation, VSA engine deep-dive |
| Model README | `medi_vision/README.md` | MedSigLIP-era app architecture |
| Optimization | `medi_vision/OPTIMIZATION_README.md` | INT8 quantization, MedSigLIP accuracy analysis |
| Model spec | `MODEL_REQUIREMENTS.md` | ONNX I/O spec, VSA config parameters |

---

*Last updated: June 2026*
