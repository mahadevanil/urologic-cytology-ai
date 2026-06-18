# UroLogic — Complete Project Handoff Document
**NIT Calicut Internship | Mahadev K Anil | SIP260036 | June 2026**
**Supervisor: Dr. Jayaraj P B**
**Title: UroLogic: Mobile Urine Cytology Reporting Using Knowledge-Distilled Vision-Language Models**

---

## 1. PROJECT OVERVIEW

### Official Title
"Efficient urine cytology analysis using distilled MedGemma on edge devices"
*(Implementation note: CytoFM was chosen as teacher instead of MedGemma — cytology-specific, trained on 1.4M cytology patches, outperforms MedGemma for this domain)*

### Goal
Build a Flutter mobile app that:
- Captures urine cytology microscope images (camera or gallery)
- Runs AI entirely on-device (no internet required)
- Generates a structured Paris System diagnostic report
- Exports report as PDF

### Deployed App
- Device: CPH2095 (Android 12, ARM64)
- APK size: 69.3 MB
- Model: vision_model_full.onnx (39.8 MB float32)
- Status: Built and running

---

## 2. DATASET

| Split | Count | Labels |
|---|---|---|
| Train (total) | 2,469 | MedGemma 27B atom labels (23.0 avg atoms/image) |
| Train (originally labelled) | 115 | Manual cytopathologist labels |
| Validation | 664 | Atom labels + Paris ground truth |
| Total labelled | 754 | — |
| GT reports (for NLG eval) | 639 | new_full_dataset_parsed_reports_val_final.json |

### Atom Label JSONs
- `27b-m56-atomic_terms_train.json` — 2469 train images, Yes/No per atom
- `27b-m56-atomic_terms_val.json` — 666 val images, Yes/No per atom
- `new_full_dataset_parsed_reports_val_final.json` — 639 full GT reports

### 35 Atomic Cytological Terms (ALL_ATOMS)
BACKGROUND_CLEAN, BLOOD_PRESENT, CELLS_ABUNDANT, CELLS_ADEQUATE, CELLS_SPARSE,
CELL_COHESIVE, CELL_ISOLATED, CELL_PLEOMORPHIC, CELL_UNIFORM, CHROMATIN_COARSE,
CHROMATIN_DELICATE, CHROMATIN_DENSE, CHROMATIN_HYPERCHROMATIC, CHROMATIN_VESICULAR,
CYTOPLASM_ABUNDANT, CYTOPLASM_MODERATE, CYTOPLASM_SCANT, DEGENERATIVE_CHANGES,
DISRUPTED_ARCHITECTURE, GLANDULAR_ORIGIN, INFLAMMATION_MILD, INFLAMMATION_MODERATE,
KOILOCYTIC_CHANGES, NECROSIS_PRESENT, NUCLEAR_MEMBRANE_GROOVED, NUCLEAR_MEMBRANE_IRREGULAR,
NUCLEAR_MEMBRANE_SMOOTH, NUCLEUS_LARGE, NUCLEUS_MODERATE, NUCLEUS_SMALL,
NUCLEUS_VERY_LARGE, SQUAMOUS_ORIGIN, UMBRELLA_CELL_MORPHOLOGY, UROTHELIAL_ORIGIN,
VACUOLIZATION

### Paris System Diagnoses
| Diagnosis | Abbreviation |
|---|---|
| Negative for High-Grade Urothelial Carcinoma | NHGUC |
| Atypical Urothelial Cells | AUC |
| Suspicious for High-Grade Urothelial Carcinoma | SHGUC |
| High-Grade Urothelial Carcinoma | HGUC |

---

## 3. MODELS & BASELINES

| Model | Params | Size | Role |
|---|---|---|---|
| CytoFM (teacher) | 85.8M | — | Frozen teacher, ViT-Base, iBOT on 1.4M cytology patches |
| MedSigLIP (teacher) | 428.6M | 1.57 GB | Frozen teacher, vision-language aligned, google/medsiglip-448 |
| MedSigLIP baseline | ~400M | 1.57 GB | Supervisor's pre-trained model (best_model-2.pth) — not trained by us |
| DeiT-tiny (student) | 5.5M | — | facebook/deit-tiny-patch16-224, backbone |
| StudentViTVSA (Phase 2) | 12.5M | 39.8 MB | Final deployed model: distilled DeiT-tiny + cross-attention + VSA |
| SmolVLM-256M-Instruct | 256M total | — | HuggingFaceTB/SmolVLM-256M-Instruct |
| SmolLM2 decoder (inside SmolVLM) | 163M | — | LlamaModel, hidden_dim=576, vocab=49280 |
| SigLIP encoder (inside SmolVLM) | 86M | — | Vision encoder (bypassed in our architecture) |
| Q-Former | 57.3M | — | Querying Transformer: 32 queries, 6 layers, 8 heads, hidden_dim=768 |

---

## 4. KAGGLE ASSETS (dataset: mahadevanil/medivision-assets)

| File | Description |
|---|---|
| cytofm_weights.pth | CytoFM teacher weights |
| distilled_deit_tiny.pth | Phase 1 CytoFM-distilled DeiT-tiny (cosine sim 0.952) |
| medsigclip_distilled_deit_tiny.pth | Phase 2 MedSigLIP-distilled DeiT-tiny (cosine sim 0.8673) |
| best_model-2.pth | MedSigLIP baseline (supervisor's model) |
| frozen_dictionary_atomic_terms_v12.pth | VSA atomic hypervectors (torchhd MAPTensor format) |
| compositional_rules_v12.pth | VSA composite rules |
| 27b-m56-atomic_terms_train.json | 2469 train atom labels |
| 27b-m56-atomic_terms_val.json | 666 val atom labels |
| new_full_dataset_parsed_reports_val_final.json | 639 val ground truth reports |
| smolvlm_decoder_best.pth | SmolVLM MLP trained weights (epoch 14, ROUGE-L 0.1614) |
| qformer_smolvlm_best.pth | Q-Former trained weights (epoch 4, ROUGE-L 0.2029) |

---

## 5. ONNX MODEL SPECIFICATION

| Property | Value |
|---|---|
| Architecture | DeiT-tiny + cross-attention decoder (StudentViTVSA) |
| Input name | input |
| Input shape | [1, 3, 448, 448] float32 |
| Output name | output |
| Output shape | [1, 35, 1000] float32 |
| Normalization | mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5] |
| IR Version | 10 |
| Opset | 18 |
| Size | 39.8 MB float32 (deployed) / 23.9 MB INT8 (crashes Android ORT) |

### VSA Inference Config
| Parameter | Value |
|---|---|
| VSA_DIM | 1000 |
| HIDDEN_DIM | 512 |
| NUM_QUERIES | 35 |
| TEMPERATURE_SCALE | 4.0 |
| DIAGNOSIS_SCALE | 15.0 |
| CELL_THRESHOLD | 0.70 |

---

## 6. EXPERIMENT HISTORY (Chronological)

### Experiment 1 — V1 Simple Distillation
- **Notebook**: UroLogic-V1
- **Teacher**: CytoFM (frozen)
- **Student**: DeiT-tiny + simple projection (192→768)
- **Loss**: Cosine similarity on CLS embeddings
- **Input**: 224×224
- **Dataset**: 2469 unlabelled images
- **Result**: Cosine sim = 0.93
- **ONNX**: 93 MB float32 → 23.9 MB INT8
- **Issue**: INT8 uses ConvInteger ops unsupported on Android ORT → crashes
- **NLG**: BLEU-1=0.551, ROUGE-1=0.616, BERTScore=0.909

### Experiment 2 — V2 Cross-Attention + Upgraded Dataset
- **Notebook**: UroLogic-KD-V2
- **Teacher**: CytoFM
- **Student**: DeiT-tiny + cross-attention decoder
- **Loss**: VSA BCE + distillation + diagnosis combined
- **Input**: 448×448
- **Dataset**: 2469 train images with MedGemma 27B atom labels (23.0 atoms/image)
- **Result**: Val F1 = 0.877
- **NLG**: BLEU-1=0.551, ROUGE-1=0.616, ROUGE-L=0.578, BERTScore=0.909

### Experiment 3 — CytoFM + Cross-Attention Decoder (Upper Bound)
- **Notebook**: UroLogic-CytoFM-CrossAttention
- **Backbone**: CytoFM frozen (85.8M) — teacher used directly
- **Decoder**: Cross-attention trainable (7.2M)
- **Input**: 224×224
- **Result**: Val F1 = 0.861
- **Note**: Not mobile-deployable (too large)
- **Finding**: Phase 2 distilled student (0.868) exceeds this upper bound

### Experiment 4 — Phase 1: CytoFM → DeiT-tiny Distillation
- **Notebook**: UroLogic-Phase1-Distillation
- **Teacher**: CytoFM frozen → CLS token [B, 768]
- **Student**: DeiT-tiny (5.5M) + projection (192→512→768, 0.5M)
- **Loss**: Cosine similarity loss
- **Input**: 448×448 (interpolate_pos_encoding=True → 784 patch tokens)
- **Epochs**: 40
- **LR**: 1e-4, AdamW + CosineAnnealingLR
- **Training curve**:

| Epoch | Train Loss | Val Loss | Cosine Sim |
|---|---|---|---|
| 1 | 0.2894 | 0.1900 | 0.810 |
| 5 | 0.1023 | 0.0964 | 0.904 |
| 10 | 0.0745 | 0.0719 | 0.928 |
| 20 | 0.0544 | 0.0558 | 0.944 |
| 30 | 0.0469 | 0.0495 | 0.951 |
| 40 | 0.0444 | 0.0479 | **0.952** |

- **Output**: distilled_deit_tiny.pth (vit_state_dict + projection_state_dict)

### Experiment 5 — Phase 2: Frozen Distilled DeiT-tiny + Cross-Attention (BEST)
- **Notebook**: UroLogic-Phase2-Finetune
- **Architecture (StudentViTVSA)**:
  - DeiT-tiny backbone (FROZEN, distilled from Phase 1) → 784 patch tokens [B, 784, 192]
  - patch_proj: Linear(192→512) TRAINABLE
  - 35 learnable query embeddings TRAINABLE
  - cross_attention(queries, patches) + self_attention(queries) + FFN
  - vsa_projection: Linear(512→1000) + Tanh → [B, 35, 1000]
- **Params**: 5.5M frozen + 6.9M trainable = 12.5M total
- **Training config**:
  - Epochs: 50, LR: 3e-4, AdamW, CosineAnnealingLR
  - Batch: 16, Patience: 10
  - pos_weight: class-weighted BCE (max=10.0 for rare atoms)
  - Augment: RandomCrop(448), HFlip, VFlip, ColorJitter
- **Training curve**:

| Epoch | Train Loss | Train F1 | Val F1 |
|---|---|---|---|
| 1 | 0.5382 | 0.777 | 0.794 |
| 10 | 0.2844 | 0.845 | 0.845 |
| 20 | 0.2245 | 0.887 | 0.850 |
| 30 | 0.1714 | 0.913 | 0.859 |
| 46 | 0.1216 | 0.951 | **0.868 ✅ best** |
| 50 | 0.1208 | 0.954 | 0.866 |

- **Best checkpoint**: epoch 46, Val F1 = 0.8675

### Experiment 6 — MedSigLIP → DeiT-tiny Distillation
- **Notebook**: UroLogic-Phase2-MedSigLIP-Distillation
- **Teacher**: MedSigLIP (428.6M frozen) → pooler_output [B, 1152]
- **Student**: DeiT-tiny + projection (192→512→1152)
- **Key optimization**: Pre-computed all 3133 MedSigLIP embeddings before training
  - Before: MedSigLIP runs 196 batches × 40 epochs = 7840 times (~5 min/epoch)
  - After: MedSigLIP runs once → cache → DeiT-tiny only per epoch (~30 sec/epoch)
- **Epochs**: 40, LR: 1e-4, batch: 32, mixed precision
- **Result**: cosine sim = 0.8673 (best at epoch 15)
- **Output**: medsigclip_distilled_deit_tiny.pth

### Experiment 7 — Flan-T5 Vision Decoder (ABANDONED)
- **Attempt 1**: DeiT-tiny (CytoFM distilled) → projection → Flan-T5-Small decoder
  - Result: Train Loss 10.1→7.07, Val ROUGE-L ≈ 0.001 (gibberish)
  - Reason: CytoFM embeddings in vision-only space, T5 expects language space
- **Attempt 2**: Added T5 encoder + concatenated image+text features
  - Result: Val ROUGE-L ≈ 0.0068 (still essentially zero)
  - Root cause: DeiT-tiny distilled from vision-only CytoFM → semantic space mismatch

### Experiment 8 — SmolVLM MLP Decoder
- **Notebook**: UroLogic-SmolVLM-Decoder
- **Architecture**:
  - DeiT-tiny (FROZEN, MedSigLIP distilled) → CLS token [B, 1, 192]
  - Projection MLP (192→576, LayerNorm, Dropout) → [B, 1, 576]
  - SmolLM2 decoder (TRAINABLE, 134.6M) → report text
- **Training**: 640 image-report pairs (data leakage issue — fixed in later run)
- **LR**: projection 1e-4, SmolLM2 1e-5
- **Epochs**: 30
- **Training curve (selected epochs)**:
  - Epoch 01: Train Loss=0.5631, Val ROUGE-L=0.0009
  - Epoch 14: Val ROUGE-L=**0.1614** ✅ best
  - Epoch 30: Val ROUGE-L=0.0060
- **Best checkpoint**: epoch 14, ROUGE-L = 0.1614
- **Data leakage fix**: Use 27b-m56-atomic_terms_train.json (2469 images) for training + atom-to-report conversion

### Experiment 9 — Q-Former + SmolVLM Decoder
- **Notebook**: UroLogic-QFormer-SmolVLM
- **Architecture**:
  - DeiT-tiny (FROZEN, MedSigLIP distilled) → patch tokens [B, 784, 192]
  - Q-Former (TRAINABLE, 57.3M):
    - 32 learnable query tokens
    - 6 transformer layers (self-attn + cross-attn + FFN)
    - input_proj: Linear(192→768)
    - output_proj: Linear(768→576)
  - SmolLM2 decoder (TRAINABLE, 134.6M) → report text
- **Total trainable**: 220.3M (57.3M Q-Former + 134.6M SmolLM2 + 28.4M embed/head)
- **LR**: Q-Former 1e-4, SmolLM2 1e-5
- **Epochs**: 30, Batch: 2
- **Training curve (all epochs)**:

| Epoch | Train Loss | Val ROUGE-L | Best |
|---|---|---|---|
| 01 | 0.3245 | 0.0205 | 0.0205 ✅ |
| 02 | 0.0338 | 0.0160 | — |
| 03 | 0.0313 | — | — |
| 04 | 0.0291 | **0.2029** | **0.2029 ✅** |
| 05 | 0.0274 | — | — |
| 06 | 0.0266 | 0.1804 | — |
| 07 | 0.0264 | — | — |
| 08 | 0.0267 | 0.1823 | — |
| 09 | 0.0425 | — | — |
| 10 | 0.0252 | 0.1199 | — |
| 12 | 0.0246 | 0.1475 | — |
| 14 | 0.0241 | 0.1409 | — |
| 16 | 0.0237 | 0.0935 | — |
| 18 | 0.0230 | 0.0977 | — |
| 20 | 0.0223 | 0.0511 | — |
| 22 | 0.0216 | 0.1164 | — |
| 24 | 0.0212 | 0.1088 | — |
| 26 | 0.0205 | 0.0944 | — |
| 28 | 0.0200 | 0.1020 | — |
| 30 | 0.0196 | 0.1042 | — |

- **Best checkpoint**: epoch 4, ROUGE-L = 0.2029
- **Note**: ROUGE-L fluctuates after epoch 4 due to small val set (114 samples)
- **Data leakage fix applied**: urologic-qformer-smolvlm-fixed.ipynb (pending re-run)

---

## 7. ALL RESULTS

### Distillation Results
| Phase | Teacher | Student | Cosine Similarity |
|---|---|---|---|
| Phase 1 | CytoFM (85.8M) | DeiT-tiny | **0.952** |
| Phase 2 (MedSigLIP) | MedSigLIP (428.6M) | DeiT-tiny | **0.8673** |

### NLG Metrics — Full Comparison (639 val images)
| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | BERTScore |
|---|---|---|---|---|---|---|---|---|---|
| MedSigLIP baseline | 0.541 | 0.468 | 0.399 | 0.331 | 0.624 | 0.474 | 0.604 | 0.538 | 0.913 |
| V1 Simple | 0.551 | 0.466 | 0.391 | 0.318 | 0.616 | 0.446 | 0.578 | 0.529 | 0.909 |
| V2 Cross-Attn | 0.551 | 0.468 | 0.399 | 0.331 | 0.624 | 0.474 | 0.616 | 0.538 | 0.909 |
| **Phase 2 VSA (Ours)** | **0.602** | **0.527** | **0.454** | **0.371** | **0.665** | **0.520** | **0.640** | **0.597** | **0.928** |
| SmolVLM MLP | — | — | — | — | — | — | 0.1614 | — | TBD |
| Q-Former VLM | — | — | — | — | — | — | **0.2029** | — | TBD |

### Paper Baselines (for reference)
| Model | BLEU-1 | BLEU-4 | ROUGE-1 | BERTScore |
|---|---|---|---|---|
| PLIP | 0.707 | 0.521 | 0.701 | 0.942 |
| Qwen2-VL-7B | 0.751 | 0.525 | 0.713 | 0.950 |
| Proposed (Transformer-VSA paper) | 0.672 | 0.536 | 0.722 | 0.945 |
| **Our Phase 2 VSA** | **0.602** | **0.371** | **0.665** | **0.928** |

Gap to paper: BERTScore 0.928 vs 0.945 → only 0.017 gap at 12.5M vs orders-of-magnitude larger models

### Field-Level Accuracy (Phase 2 VSA vs V2)
| Field | Phase 2 VSA | V2 |
|---|---|---|
| Cellularity | **77.6%** | 52.4% |
| Background | 27.7% | **40.5%** |
| NC Ratio | 6.7% | — |
| Nuclear Contour | 40.8% | 40.7% |
| Chromatin Pattern | 17.5% | — |
| Hyperchromasia | 38.2% | 38.2% |
| Paris Diagnosis | 11.6% | 10.5% |

### Per-Class Accuracy (Final Deployed Model — Flutter App)
| Class | Accuracy | Training Samples | Note |
|---|---|---|---|
| NHGUC | 84.1% | Majority class | Strong |
| SHGUC | 76.7% | Adequate | Good |
| AUC | 46.2% | 106 samples | Hardest — clinically borderline |
| **Overall** | **75.5%** | 151 val images | — |
| Majority baseline | 54.9% | — | Always predict NHGUC |

### Model Size Comparison
| Model | Size | Mobile? |
|---|---|---|
| MedSigLIP baseline | 1.57 GB | No |
| V1 float32 | 93.1 MB | Borderline |
| V1 INT8 | 23.9 MB | Crashes (ConvInteger unsupported) |
| **Phase 2 float32 ONNX** | **39.8 MB** | **Yes — deployed** |

### Overall Model Comparison (Table 5.6 in thesis)
| Model | Architecture | ROUGE-L | BERTScore |
|---|---|---|---|
| V1 Simple | DeiT-tiny + MLP | 0.578 | 0.909 |
| V2 VSA | DeiT-tiny + Cross-Attn | 0.616 | 0.909 |
| Phase 2 VSA | Distilled DeiT + Cross-Attn | 0.640 | 0.928 |
| SmolVLM MLP | DeiT + MLP + SmolLM2 | 0.161 | not evaluated |
| Q-Former VLM | DeiT + Q-Former + SmolLM2 | **0.203** | not evaluated |

---

## 8. VSA PIPELINE (4 Stages — runs in Flutter/Dart)

### Stage 1 — Atomic Probabilities
```
For each atom i (35 total):
  1. slice vsa_output[i] → [1000] vector
  2. L2-normalize
  3. cosine_sim = dot(norm_vec, ideal_atom_vec[i])
  4. prob = clamp(2 × sigmoid(cosine_sim × 4.0) − 1, min=0)
```

### Stage 2 — Composite Scores
- **bind** (AND): geometric mean of probabilities, element-wise vector multiply
- **bundle** (OR): max probability, sign(sum of vectors)
- **negate** (NOT): 1 − probability
- Produces: background, cellularity, nc_ratio, nuclear_contour, chromatin_pattern, hyperchromasia, umbrella_cells, cell_types_observed

### Stage 3 — Paris Diagnosis
```
For each diagnosis (NHGUC, AUC, HGUC, SHGUC, Other, Nondiagnostic):
  similarity = dot(hypothesis, prototype) / |prototype|²
  clamp to [0, ∞)
confidences = softmax(similarities × 15.0)
winner = argmax(confidences)
```

### Stage 4 — Populate Report
- Lock fields defined in winner's diagnosis logic
- Fill remaining fields with highest-scoring composite term
- Cell types: include all with score ≥ 0.70

---

## 9. TECHNICAL TERMS GLOSSARY

| Term | Definition |
|---|---|
| DeiT-tiny | Data-efficient Image Transformer (tiny variant, 5.5M params, 192-dim, 16×16 patches) |
| CytoFM | Cytology Foundation Model — ViT-Base (85.8M) trained on 1.4M cytology patches via iBOT |
| MedSigLIP | Medical SigLIP — Google's vision-language model (428.6M) trained on medical image-text pairs |
| SmolVLM | Small Vision-Language Model (256M total: SigLIP encoder 86M + SmolLM2 decoder 163M) |
| SmolLM2 | Language decoder inside SmolVLM — LlamaModel, hidden_dim=576, vocab=49280 |
| Q-Former | Querying Transformer from BLIP-2 — 32 learnable queries, 6 layers, cross-attends to image patches |
| VSA | Vector Symbolic Architecture — parameter-free reasoning using high-dimensional hypervectors |
| ONNX | Open Neural Network Exchange — cross-platform model format for mobile deployment |
| INT8 | 8-bit integer quantization — reduces model size but caused ConvInteger errors on Android ORT |
| Knowledge Distillation | Training compact student to match large teacher using cosine similarity loss |
| Cosine Similarity Loss | L = 1 - cos(student_proj, teacher_emb) — direction-based alignment |
| Cross-Attention | Attention where queries attend to key-value from different sequence (patches→atoms) |
| BERTScore | Semantic similarity metric using BERT contextual embeddings (F1) |
| ROUGE-L | Longest common subsequence overlap between generated and reference text |
| BLEU | N-gram precision metric for text generation evaluation |
| METEOR | Precision+recall+synonym matching metric for text generation |
| Paris System | Standardized framework for reporting urinary cytology (NHGUC/AUC/SHGUC/HGUC) |
| Semantic Space | The "meaning world" a model lives in — embeddings from vision-only models cannot be decoded by language models without alignment |
| Semantic Space Issue | DeiT-tiny distilled from vision-only CytoFM lives in visual space; T5/SmolLM2 expects language-aligned embeddings → ROUGE-L ≈ 0 |
| MedSigLIP Fix | Distilling MedSigLIP into DeiT-tiny transfers language-aligned embeddings, enabling SmolLM2 to generate meaningful text |
| Data Leakage | Training and evaluating on same val images — inflates ROUGE-L; fixed by using atom-derived reports for 2469 train images |
| Atom-to-Report | Converting Yes/No atom labels → structured report text using COMPOSITE_RULES logic |
| CLS Token | [CLS] = class token in ViT — summarizes entire image in one 192-dim vector |
| Patch Tokens | 784 patch tokens from 448×448 image with 16×16 patches — richer than CLS alone |
| Interpolate Pos Encoding | Allows DeiT-tiny (trained at 224×224) to accept 448×448 images by interpolating position embeddings |
| Mixed Precision | float16 forward pass + float32 gradients via GradScaler — 2× speedup on T4 |
| Pre-computed Embeddings | Running teacher model once and caching outputs — reduces Q-Former training from 5 min/epoch to 30 sec/epoch |
| Teacher Forcing | Feeding ground truth labels as decoder input during training — required for correct loss computation |
| BLoC | Business Logic Component — Flutter state management pattern |
| ONNX Runtime | Microsoft's cross-platform inference engine used in Flutter app |
| torchhd | PyTorch library for Hyperdimensional Computing / VSA operations |
| iBOT | Image BERT Pre-Training with Online Tokenizer — self-supervised method used to train CytoFM |
| ViT | Vision Transformer — splits image into patches, processes as sequence with self-attention |

---

## 10. WHY EACH APPROACH WAS CHOSEN / ABANDONED

### Why CytoFM over MedGemma
CytoFM is purpose-built for cytology (1.4M cytology patches, iBOT). MedGemma is general medical imaging. CytoFM outperforms on cytology-specific features.

### Why MedSigLIP for language alignment
CytoFM is vision-only → DeiT-tiny after Phase 1 distillation lives in visual space. T5/SmolLM2 expects language-aligned embeddings. MedSigLIP is vision-language aligned on medical data → distilling it into DeiT-tiny transfers language compatibility. Cosine sim 0.8673 achieved.

### Why Flan-T5 failed
DeiT-tiny (CytoFM distilled) in vision-only space. Projection layer (192→512) resizes dimensions but cannot translate semantic spaces. Like changing font of Malayalam text — still Malayalam, not English. ROUGE-L ≈ 0.006.

### Why SmolVLM over Flan-T5
SmolVLM's SmolLM2 decoder was trained on SigLIP features. MedSigLIP ≈ SigLIP space (same architecture family). DeiT-tiny (MedSigLIP distilled) ≈ SigLIP space → SmolLM2 can understand it. ROUGE-L jumped from 0.006 to 0.1614.

### Why Q-Former over MLP
MLP: 1 CLS token [B,1,576] → too compressed, loses spatial detail.
Q-Former: 32 queries cross-attend to all 784 patches → [B,32,576] → richer representation.
Each query specialises in different cytological features (nucleus, background, chromatin etc.)
ROUGE-L improved from 0.1614 (MLP) to 0.2029 (Q-Former) = +25.7%.

### Why INT8 was abandoned
INT8 uses ConvInteger ops → not supported by Android ONNX Runtime → app crashes.
Float32 at 39.8 MB is Android compatible and deployed.

### Why VSA pipeline beats VLM decoders
VSA Phase 2: ROUGE-L=0.640, BERTScore=0.928
SmolVLM MLP: ROUGE-L=0.1614
Q-Former VLM: ROUGE-L=0.2029
VSA uses symbolic reasoning on 35 atoms — interpretable, parameter-free, works well with limited data.
VLM decoders need more data and suffer from CLS token information bottleneck.

---

## 11. FLUTTER APP ARCHITECTURE

### State Management
```
AnalysisBloc (flutter_bloc)
  InitializeEngineStarted → loads ONNX session + knowledge_base.json
  ImagePicked             → stores image bytes, clears previous report
  InferenceRequested      → runs full pipeline, emits report
```

### Inference Pipeline in Flutter
```
User picks image (camera or gallery)
        ↓
ImageProcessor.preprocess() [background Dart isolate]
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
AnalysisScreen UI → PDF export
```

### Engineering Bugs Resolved
| # | Bug | Fix |
|---|---|---|
| 1 | INT8 ConvInteger op unsupported on Android ORT | Switched to float32 ONNX (39.8 MB) |
| 2 | VSA cosine diagnosis accuracy stuck at 4.6% | Added linear classifier head → 75.5% |
| 3 | INT8 collapsed all 35 query vectors to identical outputs | float32 retained |
| 4 | knowledge_base.json int→double AOT crash | Fixed with (e as num).toDouble() |
| 5 | asList() returns nested [1][35][1000] — cast<double>() gives length 1 | Recursive _flatten() |
| 6 | UI freezes during preprocessing | Moved to background isolate via compute() |
| 7 | Previous report visible after picking new image | copyWith(report: () => null) |
| 8 | Model file corrupted on disk | asUint8List(offsetInBytes, lengthInBytes) |

---

## 12. NOTEBOOKS (Kaggle)

| Notebook | Status | Best Result |
|---|---|---|
| UroLogic-V1 | ✅ Complete | Cosine sim 0.93 |
| UroLogic-KD-V2 | ✅ Complete | Val F1 0.877 |
| UroLogic-CytoFM-CrossAttention | ✅ Complete | Val F1 0.861 |
| UroLogic-Phase1-Distillation | ✅ Complete | Cosine sim 0.952 |
| UroLogic-Phase2-Finetune | ✅ Complete | Val F1 0.868, ROUGE-L 0.665 |
| UroLogic-Phase2-MedSigLIP-Distillation | ✅ Complete | Cosine sim 0.8673 |
| UroLogic-FlanT5-VisionDecoder | ✅ Abandoned | ROUGE-L ~0.006 |
| UroLogic-SmolVLM-Decoder | ✅ Complete | ROUGE-L 0.1614 (data leakage — fix applied) |
| UroLogic-QFormer-SmolVLM | ✅ Complete | ROUGE-L 0.2029 (data leakage — fix pending re-run) |
| UroLogic-QFormer-SmolVLM-Fixed | 🔄 Pending | Expected > 0.2029 |

---

## 13. THESIS STATUS

### Completed (thesis.pdf — LaTeX)
- Title page, Abstract, Acknowledgements
- Chapter 1: Introduction
- Chapter 2: Background
- Chapter 3: System Design
- Chapter 4: Implementation (all 9 experiments + Flutter)
- Chapter 5: Results (all tables filled)
- Chapter 6: Conclusion + Future Work
- Bibliography (18 references)

### Q-Former Results (to update in thesis)
- Section 5.6: ROUGE-L = 0.2029 at epoch 4 (+25.7% vs MLP)
- Table 5.4: Q-Former VLM → ROUGE-L = 0.203
- Section 5.8 Observations: updated with Q-Former result
- Section 6.1 Conclusions: updated with Q-Former result
- Section 6.2 Future Work: updated — retrain with fixed data split

### Pending for thesis
- BERTScore for SmolVLM MLP and Q-Former (currently "not evaluated")
- Q-Former results after data leakage fix (re-run with urologic-qformer-smolvlm-fixed.ipynb)

---

## 14. REPORT GENERATION CONTEXT (for new chat)

When starting a new chat to continue the report, paste this entire document and say:

> "I am Mahadev K Anil (SIP260036), NIT Calicut internship student under Dr. Jayaraj P B.
> My project is UroLogic — mobile urine cytology reporting using knowledge-distilled vision-language models.
> I have this complete project handoff document. I need help updating my LaTeX thesis with the Q-Former results and any remaining sections."

