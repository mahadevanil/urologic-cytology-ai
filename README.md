<picture>
  <source media="(max-width: 543.98px) and (prefers-color-scheme: dark)" srcset="docs/readme/hero-narrow-dark.svg">
  <source media="(max-width: 543.98px)" srcset="docs/readme/hero-narrow-light.svg">
  <source media="(max-width: 1011.98px) and (prefers-color-scheme: dark)" srcset="docs/readme/hero-mid-dark.svg">
  <source media="(max-width: 1011.98px)" srcset="docs/readme/hero-mid-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/hero-wide-dark.svg">
  <img src="docs/readme/hero-wide-light.svg" alt="UroLogic: mobile urine cytology reporting with knowledge-distilled vision-language models. Fully offline, Android with ONNX Runtime, NIT Calicut 2026. Animation: a cytology image is scanned, a 39.8 MB DeiT-tiny model runs on the phone, and the five fields of a Paris System report fill in." width="100%">
</picture>

UroLogic reads a photo of a urine cytology slide and writes a structured report in the Paris System format, entirely on an Android phone. The model is distilled from large medical foundation models down to 39.8 MB, so it runs offline, with no server and no internet connection.

<picture>
  <source media="(max-width: 543.98px) and (prefers-color-scheme: dark)" srcset="docs/readme/glance-narrow-dark.svg">
  <source media="(max-width: 543.98px)" srcset="docs/readme/glance-narrow-light.svg">
  <source media="(max-width: 1011.98px) and (prefers-color-scheme: dark)" srcset="docs/readme/glance-mid-dark.svg">
  <source media="(max-width: 1011.98px)" srcset="docs/readme/glance-mid-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/glance-wide-dark.svg">
  <img src="docs/readme/glance-wide-light.svg" alt="At a glance: 39.8 MB deployed model that runs fully offline; ROUGE-L 0.640 and BERTScore 0.928 for Phase 2 VSA; cosine similarity 0.952 to the CytoFM teacher." width="100%">
</picture>

<p>
<a href="docs/mahadev_k_anil_report.pdf"><b>Thesis (PDF)</b></a> &nbsp;·&nbsp;
<a href="docs/PROJECT_PROGRESS.md">Experiment log</a> &nbsp;·&nbsp;
<a href="docs/MODEL_REQUIREMENTS.md">ONNX model spec</a> &nbsp;·&nbsp;
<a href="docs/urologic_project_handoff.md">Technical handoff</a>
</p>

> **NIT Calicut Summer Internship Project, June 2026**<br>
> **Author:** Mahadev K Anil (SIP260036)<br>
> **Supervisor:** Dr. Jayaraj P B, Department of Computer Science and Engineering, NIT Calicut

---

## How it works

Two report pipelines share the same small image encoder. The **VSA path** is the one deployed in the app: a cross-attention decoder predicts 35 atomic findings, and a parameter-free vector-symbolic reasoning step turns them into the report fields. The **Q-Former path** instead feeds image tokens to a small language model that writes the report as free text.

<picture>
  <source media="(max-width: 543.98px) and (prefers-color-scheme: dark)" srcset="docs/readme/pipelines-narrow-dark.svg">
  <source media="(max-width: 543.98px)" srcset="docs/readme/pipelines-narrow-light.svg">
  <source media="(max-width: 1011.98px) and (prefers-color-scheme: dark)" srcset="docs/readme/pipelines-mid-dark.svg">
  <source media="(max-width: 1011.98px)" srcset="docs/readme/pipelines-mid-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/pipelines-wide-dark.svg">
  <img src="docs/readme/pipelines-wide-light.svg" alt="Two report pipelines. VSA path, the deployed one: 448 by 448 image, frozen CytoFM-distilled DeiT-tiny, cross-attention decoder with 35 atom queries, 4-stage parameter-free VSA reasoning, structured Paris System report; ROUGE-L 0.640, BERTScore 0.928. Q-Former path: image, frozen MedSigLIP-distilled DeiT-tiny, Q-Former with 32 queries and 6 layers, 134.6M SmolLM2 decoder, generated report text; ROUGE-L 0.483, METEOR 0.570." width="100%">
</picture>

<details>
<summary><b>Tensor shapes</b></summary>

```
VSA Path (Best NLG):
  Image (448×448)
      ↓
  DeiT-tiny (FROZEN, CytoFM distilled)
      ↓ patch tokens [B, 784, 192]
  Cross-Attention Decoder (35 atom queries)
      ↓ [B, 35, 1000] VSA hypervectors
  4-Stage VSA Reasoning (parameter-free)
      ↓
  Structured Paris System Report
  ROUGE-L=0.640, BERTScore=0.928

Q-Former Path:
  Image (448×448)
      ↓
  DeiT-tiny (FROZEN, MedSigLIP distilled)
      ↓ patch tokens [B, 784, 192]
  Q-Former (32 learnable queries, 6 layers, 57.3M)
      ↓ [B, 32, 576]
  SmolLM2 Decoder (134.6M)
      ↓
  Generated Report Text
  ROUGE-L=0.483, METEOR=0.570, BERTScore=0.890
```

</details>

## Knowledge distillation

The phone model is a 5.5M-parameter DeiT-tiny, trained to reproduce the embeddings of two much larger teachers. The bars below are drawn to the same scale.

<picture>
  <source media="(max-width: 543.98px) and (prefers-color-scheme: dark)" srcset="docs/readme/distillation-narrow-dark.svg">
  <source media="(max-width: 543.98px)" srcset="docs/readme/distillation-narrow-light.svg">
  <source media="(max-width: 1011.98px) and (prefers-color-scheme: dark)" srcset="docs/readme/distillation-mid-dark.svg">
  <source media="(max-width: 1011.98px)" srcset="docs/readme/distillation-mid-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/distillation-wide-dark.svg">
  <img src="docs/readme/distillation-wide-light.svg" alt="Knowledge distillation, drawn to scale. Phase 1: CytoFM, 85.8 million parameters, distilled into DeiT-tiny, 5.5 million, 15.6 times smaller, cosine similarity 0.952. Phase 2: MedSigLIP, 428.6 million parameters, distilled into DeiT-tiny, 77.9 times smaller, cosine similarity 0.867." width="100%">
</picture>

| Phase | Teacher | Cosine Similarity |
|---|---|---|
| Phase 1 | CytoFM (85.8M) | **0.952** |
| Phase 2 | MedSigLIP (428.6M) | **0.867** |

---

## Results

<picture>
  <source media="(max-width: 543.98px) and (prefers-color-scheme: dark)" srcset="docs/readme/results-narrow-dark.svg">
  <source media="(max-width: 543.98px)" srcset="docs/readme/results-narrow-light.svg">
  <source media="(max-width: 1011.98px) and (prefers-color-scheme: dark)" srcset="docs/readme/results-mid-dark.svg">
  <source media="(max-width: 1011.98px)" srcset="docs/readme/results-mid-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/results-wide-dark.svg">
  <img src="docs/readme/results-wide-light.svg" alt="ROUGE-L on 639 validation reports, higher is better. MedSigLIP baseline 0.604 (BERTScore 0.913); V1 Simple 0.578 (BERTScore 0.909); V2 Cross-Attn 0.616 (BERTScore 0.909); Phase 2 VSA 0.640 (BERTScore 0.928); SmolVLM MLP 0.168 (BERTScore 0.821); Q-Former Greedy 0.426 (BERTScore 0.882); Q-Former V2 0.483 (BERTScore 0.890). Phase 2 VSA scores highest." width="100%">
</picture>

### NLG Metrics: Full Comparison (639 val images)

| Model | BLEU-1 | BLEU-4 | ROUGE-1 | ROUGE-L | METEOR | BERTScore |
|---|---|---|---|---|---|---|
| MedSigLIP baseline | 0.541 | 0.331 | 0.624 | 0.604 | 0.538 | 0.913 |
| V1 Simple | 0.551 | 0.318 | 0.616 | 0.578 | 0.529 | 0.909 |
| V2 Cross-Attn | 0.551 | 0.331 | 0.624 | 0.616 | 0.538 | 0.909 |
| **Phase 2 VSA** | **0.602** | **0.371** | **0.665** | **0.640** | **0.597** | **0.928** |
| SmolVLM MLP | 0.024 | 0.004 | 0.175 | 0.168 | 0.037 | 0.821 |
| Q-Former Greedy | 0.348 | 0.163 | 0.464 | 0.426 | 0.490 | 0.882 |
| **Q-Former V2** | **0.410** | **0.200** | **0.533** | **0.483** | **0.570** | **0.890** |

### Field-Level Accuracy (Phase 2 VSA, 639 val images)

| Field | Phase 2 VSA | V2 |
|---|---|---|
| Cellularity | **77.6%** | 52.4% |
| Background | 27.7% | 40.5% |
| Nuclear Contour | 40.8% | 40.7% |
| Hyperchromasia | 38.2% | 38.2% |
| Paris Diagnosis | 11.6% | 10.5% |

---

## Experiments

| # | Notebook | Description | Best Result |
|---|---|---|---|
| 1 | `01_cytology_study` | Initial cytology data exploration | — |
| 2 | `02_cytology_distillation` | Early distillation experiments | — |
| 3 | `03_urologic_v1_simple` | CytoFM→DeiT-tiny, simple MLP | Cosine sim 0.93 |
| 4 | `04_urologic_v2_cross_attention` | Cross-attention decoder + VSA | Val F1 0.877 |
| 5 | `05_urologic_cytofm_cross_attention` | CytoFM direct upper bound check | Val F1 0.861 |
| 6 | `06_urologic_phase1_distillation` | Full CytoFM→DeiT-tiny distillation | **Cosine sim 0.952** |
| 7 | `07_urologic_phase2_vsa_pipeline` | Frozen DeiT + cross-attn + VSA | **ROUGE-L 0.640, BERTScore 0.928** |
| 8 | `08_urologic_medsigclip_distillation` | MedSigLIP→DeiT-tiny distillation | **Cosine sim 0.867** |
| 9 | `09_urologic_flant5_decoder_abandoned` | Flan-T5 decoder (abandoned) | ROUGE-L ~0.006 |
| 10 | `10_urologic_smolvlm_decoder` | DeiT + MLP + SmolLM2 decoder | ROUGE-L 0.168 |
| 11 | `11_urologic_smolvlm_inference` | SmolVLM MLP inference + evaluation | Full NLG metrics |
| 12 | `12_urologic_qformer_smolvlm` | DeiT + Q-Former + SmolLM2 decoder | **ROUGE-L 0.483** |
| 13 | `13_urologic_qformer_inference` | Q-Former inference + evaluation | Full NLG metrics |

---

## Models

### Teacher Models (Frozen)

| Model | Params | Source | Role |
|---|---|---|---|
| CytoFM | 85.8M | IEEE CVMI @ CVPR 2025 | Phase 1 teacher: cytology visual knowledge |
| MedSigLIP | 428.6M | google/medsiglip-448 | Phase 2 teacher: language-aligned medical embeddings |

### Student Models

| Model | Params | Description |
|---|---|---|
| DeiT-tiny Phase 1 | 5.5M | CytoFM-distilled, cosine sim 0.952 |
| DeiT-tiny Phase 2 | 5.5M | MedSigLIP-distilled, cosine sim 0.867 |
| StudentViTVSA | 12.5M | Phase 1 DeiT-tiny + cross-attention + VSA, **deployed model** |
| SmolVLM MLP | 168.6M | MedSigLIP DeiT-tiny + MLP + SmolLM2 |
| Q-Former + SmolVLM | 225.8M | MedSigLIP DeiT-tiny + Q-Former + SmolLM2 |

### ONNX Deployment Model

| Property | Value |
|---|---|
| Architecture | StudentViTVSA (DeiT-tiny + cross-attention) |
| Input | `input`: [1, 3, 448, 448] float32 |
| Output | `output`: [1, 35, 1000] float32 |
| Normalization | mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5] |
| Size | 39.8 MB (float32, Android compatible) |

---

## Flutter App

The mobile application includes:
- Camera capture and gallery image selection
- On-device ONNX Runtime inference (39.8 MB model)
- BLoC state management
- 4-stage VSA reasoning engine (pure Dart)
- Paris System report display
- PDF export
- Fully offline, no internet required

**Deployment:** Android (ARM64), APK 69.3 MB

---

## Dataset

| Split | Count | Labels |
|---|---|---|
| Train | 2,469 | 35 atomic term labels (MedGemma 27B annotation) |
| Validation | 664 | 35 atomic terms + 639 full Paris System reports |
| **Total labelled** | **754** | — |

**Note:** Model weights (`.pth`, `.onnx`) are hosted on Kaggle dataset
`mahadevanil/medivision-assets` and are not included in this repository
due to file size constraints.

## Training Environment

- Platform: Kaggle Notebooks (Tesla T4, 16GB VRAM)
- PyTorch 2.10.0+cu128
- Transformers 4.47.0
- torchhd (VSA operations)
- ONNX Runtime (mobile inference)
- Mixed precision (float16) throughout

---

## Repository Structure

```
urologic-cytology-ai/
│
├── notebooks/
│   ├── 01_cytology_study.ipynb
│   ├── 02_cytology_distillation.ipynb
│   ├── 03_urologic_v1_simple.ipynb
│   ├── 04_urologic_v2_cross_attention.ipynb
│   ├── 05_urologic_cytofm_cross_attention.ipynb
│   ├── 06_urologic_phase1_distillation.ipynb
│   ├── 07_urologic_phase2_vsa_pipeline.ipynb
│   ├── 08_urologic_medsigclip_distillation.ipynb
│   ├── 09_urologic_flant5_decoder_abandoned.ipynb
│   ├── 10_urologic_smolvlm_decoder.ipynb
│   ├── 11_urologic_smolvlm_inference.ipynb
│   ├── 12_urologic_qformer_smolvlm.ipynb
│   └── 13_urologic_qformer_inference.ipynb
│
├── docs/
│   ├── mahadev_k_anil_report.pdf         # Full internship thesis (LaTeX)
│   ├── PROJECT_PROGRESS.md               # Detailed experiment log
│   ├── MODEL_REQUIREMENTS.md             # ONNX model specification
│   ├── urologic_project_handoff.md       # Complete technical handoff
│   └── readme/                           # Diagrams in this README (SVG)
│
└── README.md
```

---

## References

1. Barkan et al. *The Paris System for Reporting Urinary Cytology*. Springer, 2016.
2. Hinton, Vinyals, Dean. *Distilling the Knowledge in a Neural Network*. NeurIPS Workshop, 2015.
3. Touvron et al. *Training Data-Efficient Image Transformers (DeiT)*. ICML, 2021.
4. Plate. *Holographic Reduced Representations*. IEEE Transactions on Neural Networks, 1995.
5. Google. *Flutter Framework*. 2024.
6. Microsoft. *ONNX Runtime*. 2024.
7. Kalinichenko et al. *CytoFM: Foundation Model for Cytology*. IEEE CVMI @ CVPR, 2025.
8. Google Research. *MedSigLIP*. HuggingFace: google/medsiglip-448, 2024.
9. HuggingFaceTB. *SmolVLM-256M-Instruct*. HuggingFace, 2024.
10. Li et al. *BLIP-2*. ICML, 2023.
11. Dosovitskiy et al. *An Image is Worth 16x16 Words*. ICLR, 2021.

## Citation

```
@misc{urologic2026,
  author    = {Mahadev K Anil},
  title     = {UroLogic: Mobile Urine Cytology Reporting Using
               Knowledge-Distilled Vision-Language Models},
  year      = {2026},
  note      = {NIT Calicut Summer Internship,
               Supervisor: Dr. Jayaraj P B}
}
```

---

<sub>NIT Calicut · Department of Computer Science and Engineering · June 2026<br>
Guide: Arathy Miss · Senior Researcher: Prakash</sub>
