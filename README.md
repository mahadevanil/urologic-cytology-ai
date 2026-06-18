# UroLogic 🔬
### Mobile Urine Cytology Reporting Using Knowledge-Distilled Vision-Language Models

> **NIT Calicut Summer Internship Project — June 2026**
> **Author:** Mahadev K Anil (SIP260036)
> **Supervisor:** Dr. Jayaraj P B, Department of Computer Science and Engineering, NIT Calicut

---

## Overview

UroLogic is a mobile-first, fully offline system for automated urine cytology analysis and Paris System report generation. It runs entirely on-device using a compact AI model distilled from large medical foundation models — no internet connection required.

### Key Results

| Metric | Value |
|---|---|
| Best NLG ROUGE-L (Phase 2 VSA) | **0.640** |
| Best NLG BERTScore (Phase 2 VSA) | **0.928** |
| SmolVLM MLP ROUGE-L | 0.161 |
| Q-Former + SmolVLM ROUGE-L | **0.203** (+25.7% vs MLP) |
| CytoFM → DeiT-tiny cosine similarity | **0.952** |
| MedSigLIP → DeiT-tiny cosine similarity | **0.867** |
| Deployed model size | **39.8 MB** (float32 ONNX) |
| On-device inference | ✅ Fully offline |

---

## Architecture

```
                    KNOWLEDGE DISTILLATION PIPELINE
                    ================================

Phase 1:   CytoFM (85.8M) ──distill──▶ DeiT-tiny (5.5M)
           [Visual cytology knowledge]    cosine_sim = 0.952

Phase 2:   MedSigLIP (428.6M) ──distill──▶ DeiT-tiny (5.5M)
           [Language-aligned medical]       cosine_sim = 0.867


                    REPORT GENERATION PIPELINES
                    ===========================

VSA Path (Best):
  Image (448×448)
      ↓
  DeiT-tiny (FROZEN, CytoFM distilled)
      ↓ patch tokens [B, 784, 192]
  Cross-Attention Decoder (35 atom queries)
      ↓ [B, 35, 1000] VSA hypervectors
  4-Stage VSA Reasoning (parameter-free)
      ↓
  Paris System Report
  ROUGE-L=0.640, BERTScore=0.928

VLM Path (Q-Former):
  Image (448×448)
      ↓
  DeiT-tiny (FROZEN, MedSigLIP distilled)
      ↓ patch tokens [B, 784, 192]
  Q-Former (32 learnable queries, 6 layers, 57.3M)
      ↓ [B, 32, 576]
  SmolLM2 Decoder (134.6M)
      ↓
  Generated Report Text
  ROUGE-L=0.203
```

---

## Repository Structure

```
urologic/
│
├── notebooks/
│   ├── 01_load_cytofm_weights.ipynb          # CytoFM weight loading example
│   ├── 02_urologic_v1_simple_distillation.ipynb  # V1: baseline distillation
│   ├── 03_urologic_v2_cross_attention.ipynb  # V2: cross-attention decoder
│   ├── 04_urologic_phase1_distillation.ipynb # Phase 1: CytoFM→DeiT-tiny (0.952)
│   ├── 05_urologic_phase2_vsa_pipeline.ipynb # Phase 2: best VSA model (ROUGE-L 0.640)
│   ├── 06_urologic_medsigclip_distillation.ipynb # MedSigLIP→DeiT-tiny (0.867)
│   ├── 07_urologic_smolvlm_decoder.ipynb     # SmolVLM MLP decoder (ROUGE-L 0.161)
│   └── 08_urologic_qformer_smolvlm.ipynb     # Q-Former + SmolVLM (ROUGE-L 0.203)
│
├── docs/
│   ├── thesis.pdf                            # Full internship thesis (LaTeX)
│   ├── PROJECT_PROGRESS.md                   # Detailed experiment log
│   ├── MODEL_REQUIREMENTS.md                 # ONNX model specification
│   └── urologic_project_handoff.md           # Complete technical handoff
│
└── README.md                                 # This file
```

---

## Experiments

| # | Notebook | Description | Best Result |
|---|---|---|---|
| 1 | `01_load_cytofm_weights` | CytoFM ViT-Base weight loading | — |
| 2 | `02_urologic_v1_simple_distillation` | CytoFM→DeiT-tiny, simple MLP | Cosine sim 0.93 |
| 3 | `03_urologic_v2_cross_attention` | Cross-attention decoder + VSA | Val F1 0.877 |
| 4 | `04_urologic_phase1_distillation` | Full CytoFM→DeiT-tiny distillation | **Cosine sim 0.952** |
| 5 | `05_urologic_phase2_vsa_pipeline` | Frozen DeiT + cross-attn + VSA | **ROUGE-L 0.640, BERTScore 0.928** |
| 6 | `06_urologic_medsigclip_distillation` | MedSigLIP→DeiT-tiny (lang. alignment) | **Cosine sim 0.867** |
| 7 | `07_urologic_smolvlm_decoder` | DeiT + MLP + SmolLM2 decoder | ROUGE-L 0.161 |
| 8 | `08_urologic_qformer_smolvlm` | DeiT + Q-Former + SmolLM2 decoder | **ROUGE-L 0.203** |

---

## Models

### Teacher Models (Frozen — not trained by us)

| Model | Params | Source | Role |
|---|---|---|---|
| CytoFM | 85.8M | [IEEE CVMI @ CVPR 2025](https://github.com/cytofm) | Phase 1 teacher — cytology visual knowledge |
| MedSigLIP | 428.6M | [google/medsiglip-448](https://huggingface.co/google/medsiglip-448) | Phase 2 teacher — language-aligned medical embeddings |

### Student Models (Trained by us)

| Model | Params | Description |
|---|---|---|
| DeiT-tiny (Phase 1) | 5.5M | CytoFM-distilled, cosine sim 0.952 |
| DeiT-tiny (Phase 2 MedSigLIP) | 5.5M | MedSigLIP-distilled, cosine sim 0.867 |
| StudentViTVSA | 12.5M | Phase 1 DeiT-tiny + cross-attention + VSA head — **deployed model** |
| SmolVLM MLP | 168.6M | MedSigLIP DeiT-tiny + MLP + SmolLM2 |
| Q-Former + SmolVLM | 225.8M | MedSigLIP DeiT-tiny + Q-Former + SmolLM2 |

### ONNX Deployment Model

| Property | Value |
|---|---|
| Architecture | StudentViTVSA (DeiT-tiny + cross-attention) |
| Input | `input`: [1, 3, 448, 448] float32 |
| Output | `output`: [1, 35, 1000] float32 |
| Normalization | mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5] |
| Size | 39.8 MB (float32) |
| Deployment | Android (ONNX Runtime) |

---

## Results

### NLG Metrics — Full Comparison (639 val images)

| Model | BLEU-1 | BLEU-4 | ROUGE-1 | ROUGE-L | METEOR | BERTScore |
|---|---|---|---|---|---|---|
| MedSigLIP baseline | 0.541 | 0.331 | 0.624 | 0.604 | 0.538 | 0.913 |
| V1 Simple | 0.551 | 0.318 | 0.616 | 0.578 | 0.529 | 0.909 |
| V2 Cross-Attn | 0.551 | 0.331 | 0.624 | 0.616 | 0.538 | 0.909 |
| **Phase 2 VSA (Ours)** | **0.602** | **0.371** | **0.665** | **0.640** | **0.597** | **0.928** |
| SmolVLM MLP | — | — | — | 0.161 | — | — |
| **Q-Former VLM (Ours)** | — | — | — | **0.203** | — | — |

### Field-Level Accuracy (Phase 2 VSA)

| Field | Phase 2 VSA | V2 |
|---|---|---|
| Cellularity | **77.6%** | 52.4% |
| Background | 27.7% | 40.5% |
| Nuclear Contour | 40.8% | 40.7% |
| Hyperchromasia | 38.2% | 38.2% |
| Paris Diagnosis | 11.6% | 10.5% |

### Mobile App Classification (3-class Paris System)

| Class | Accuracy |
|---|---|
| NHGUC | 84.1% |
| SHGUC | 76.7% |
| AUC | 46.2% |
| **Overall** | **75.5%** |

---

## VSA Pipeline (4-Stage, Parameter-Free)

The VSA reasoning module runs entirely in Dart on the mobile device:

```
Stage 1 — Atomic Probabilities
  ONNX output [1, 35, 1000] → cosine similarity with atom hypervectors
  → 35 atomic probabilities (e.g., NUCLEUS_LARGE=0.92, CHROMATIN_DENSE=0.87)

Stage 2 — Composite Scores
  Atoms combined using COMPOSITE_RULES (bind=geometric mean, bundle=max)
  → cellularity, background, nc_ratio, nuclear_contour, chromatin_pattern...

Stage 3 — Paris Diagnosis
  Composite scores matched against 4 Paris System prototypes
  → softmax(similarities × 15.0) → winner diagnosis + confidence

Stage 4 — Report Population
  Diagnosis logic locks fields → remaining fields filled by highest score
  → structured Paris System report
```

---

## Dataset

Images: urine cytology microscope slides (NIT Calicut)

| Split | Count | Labels |
|---|---|---|
| Train | 2,469 | 35 atomic term labels (MedGemma 27B annotation) |
| Validation | 664 | 35 atomic terms + 639 full Paris System reports |
| **Total labelled** | **754** | — |

Labels follow The Paris System for Reporting Urinary Cytology (Springer, 2016):
- **NHGUC** — Negative for High-Grade Urothelial Carcinoma
- **AUC** — Atypical Urothelial Cells
- **SHGUC** — Suspicious for High-Grade Urothelial Carcinoma
- **HGUC** — High-Grade Urothelial Carcinoma (planned 4th class)

---

## Training Environment

- Platform: Kaggle Notebooks (Tesla T4, 16GB VRAM)
- PyTorch 2.10.0+cu128
- Transformers 4.47.0
- torchhd (VSA operations)
- ONNX Runtime (inference)
- Mixed precision (float16) throughout

---

## Key Technical Decisions

### Why CytoFM over MedGemma
CytoFM is purpose-built for cytology (iBOT on 1.4M cytology patches). MedGemma is general medical imaging. CytoFM outperforms for cytology-specific feature learning.

### Why MedSigLIP distillation was necessary
DeiT-tiny distilled from CytoFM (vision-only) lives in visual semantic space. SmolLM2 decoder expects language-aligned embeddings. MedSigLIP bridges this gap — its vision encoder is aligned to medical language space. Distilling MedSigLIP into DeiT-tiny enables SmolLM2 to understand DeiT-tiny features (ROUGE-L 0→0.161).

### Why Q-Former over simple MLP
MLP uses single CLS token [B,1,576] — compressed image summary loses spatial detail.
Q-Former uses 32 learnable queries [B,32,576] — each query cross-attends to all 784 patches and specialises in different cytological features (nucleus, chromatin, background etc.).
Result: ROUGE-L 0.161 → 0.203 (+25.7%).

### Why VSA beats VLM decoders (currently)
VSA uses symbolic reasoning on 35 clinically meaningful atoms — interpretable and parameter-free. VLM decoders (SmolVLM, Q-Former) need more training data than the 640 samples available. With proper training data (2469 images + atom-derived reports) and future runs, VLM decoders are expected to improve further.

---

## Flutter App

The mobile application (separate repository) includes:
- Camera capture and gallery image selection
- On-device ONNX Runtime inference
- BLoC state management
- 4-stage VSA reasoning engine (pure Dart)
- Paris System report display
- PDF export
- Fully offline — no internet required

**Deployment**: Android (ARM64), APK size 69.3 MB, Model 39.8 MB

---

## References

1. Barkan et al. *The Paris System for Reporting Urinary Cytology*. Springer, 2016.
2. Kalinichenko et al. *CytoFM: Foundation Model for Cytology*. IEEE CVMI @ CVPR, 2025.
3. Touvron et al. *Training Data-Efficient Image Transformers (DeiT)*. ICML, 2021.
4. Google Research. *MedSigLIP*. HuggingFace: google/medsiglip-448, 2024.
5. Hinton, Vinyals, Dean. *Distilling the Knowledge in a Neural Network*. NeurIPS Workshop, 2015.
6. Li et al. *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*. ICML, 2023.
7. HuggingFaceTB. *SmolVLM-256M-Instruct*. HuggingFace, 2024.
8. Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR, 2021.
9. Plate. *Holographic Reduced Representations*. IEEE Transactions on Neural Networks, 1995.
10. Microsoft. *ONNX Runtime*. 2024.

---

## Citation

```
@misc{urologic2026,
  author    = {Mahadev K Anil},
  title     = {UroLogic: Mobile Urine Cytology Reporting Using 
               Knowledge-Distilled Vision-Language Models},
  year      = {2026},
  note      = {NIT Calicut Summer Internship Project, 
               Supervisor: Dr. Jayaraj P B}
}
```

---

*NIT Calicut | Department of Computer Science and Engineering | June 2026*
