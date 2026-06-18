# Model Requirements & Specifications

## ONNX Model — `vision_model.onnx`

| Property | Value |
|---|---|
| Architecture | DeiT-tiny (Vision Transformer) |
| IR Version | 10 |
| Opset | 18 |
| Producer | PyTorch |
| Total Nodes | 557 |
| Initializers (weights) | 257 |
| External data file | `vision_model.onnx.data` (must be in same directory) |

### Input
| Property | Value |
|---|---|
| Name | `input` |
| Shape | `[1, 3, 448, 448]` |
| dtype | float32 |
| Normalization | mean `[0.5, 0.5, 0.5]`, std `[0.5, 0.5, 0.5]` |

### Output
| Property | Value |
|---|---|
| Name | `output` |
| Shape | `[1, 35, 1000]` |
| dtype | float32 |
| Meaning | 35 queries × 1000 VSA dimensions |

---

## VSA Knowledge — `compiled_vsa_knowledge.pth`

| Key | Type | Description |
|---|---|---|
| `ALL_ATOMS` | List | 35 cytological atomic concept names |
| `atomic_dict` (FBD) | Dict of tensors | Hypervector per atom, shape `[1000]` |
| `COMPOSITE_RULES` | Dict | Logic trees combining atoms |
| `DIAGNOSIS_DEFS` | Dict | Paris System diagnosis definitions |
| `diag_vsa` | Dict of tensors | Prototype hypervector per diagnosis |
| `comp_vsa` | Dict of tensors | Pre-computed composite hypervectors |
| `REPORT_LABEL` | Dict | Human-readable label mapping |

---

## Inference Configuration

| Parameter | Value |
|---|---|
| `VSA_DIM` | 1000 |
| `HIDDEN_DIM` | 512 |
| `NUM_QUERIES` | 35 (= `len(ALL_ATOMS)`) |
| `TEMPERATURE_SCALE` | 4.0 (atomic similarity sharpening) |
| `DIAGNOSIS_SCALE` | 15.0 (softmax sharpening) |
| `CELL_THRESHOLD` | 0.70 (minimum confidence to report a cell type) |
