# LeSANet

**See the Lesion, Not the Background: Reliability-Aware Prototype Matching for In-Context PET/CT Tumor Segmentation**

LeSANet is a 3D in-context segmentation network for PET/CT tumor lesions. Given one query and two annotated support examples, it combines the query prediction with reliability-weighted lesion-versus-background prototype matching. It is designed to preserve sparse lesion cues and reduce interference from physiological tracer uptake.

![LeSANet architecture](assets/architecture.png)

## Method

- **Prototype Matching Module (PMM).** A shared encoder processes the query and supports. Native-grid support masks are average-pooled to the 48³ feature grid to preserve fractional contributions from small lesions. Each support provides one foreground prototype and up to two background prototypes, separated by the 85th percentile of background PET uptake. Query matching uses foreground cosine similarity minus the strongest background similarity.
- **Support Reliability Weighting (SRW).** Ten detached quality statistics describe support representation quality and query-support agreement. A shared `10 -> 16 -> 1` MLP with a Tanh hidden activation produces support scores. For two supports, weights are `0.1 + 0.8 * softmax(scores)`, initially uniform. The fused spatial bias is scaled by a learned positive coefficient, upsampled, and added to query decoder logits.
- **Reverse Prototype Supervision (RPS).** During training, prototypes built from the labeled query predict the support masks. This reuses encoded features and uses a fixed matching scale of 10. Empty-foreground queries skip reverse supervision. Query ground truth is not used at inference.
- **Four-cycle lesion sampling (Cycle).** The paper alternates foreground-voxel, body-region, small-lesion-centered, and general lesion-centered sampling over four epochs. This is a data-pipeline strategy and is not implemented in this model-only release.
- **Deep Supervision (DS).** A 1×1×1 auxiliary head supervises the 48³ decoder features after upsampling to the native 96³ grid.

## Results

Evaluation is performed within **96×96×96 ROIs at native voxel spacing**. The in-domain test sets contain 100 AutoPET-FDG scans and 108 AutoPET-PSMA scans with nonempty tumor annotations. Tables report mean values: Dice, PPV, and sensitivity are percentages; HD95 is in mm and is aggregated over finite values. Higher ↑ or lower ↓ values indicate better performance. Best values within each comparison are **bold**.

### In-domain segmentation

#### AutoPET-FDG

| Method | Dice ↑ | PPV ↑ | Sensitivity ↑ | HD95 ↓ |
| --- | ---: | ---: | ---: | ---: |
| nnU-Net | 66.13 | 76.67 | 69.76 | 45.36 |
| MedFormer | 74.03 | 79.13 | 77.77 | 32.19 |
| SwinUNETR | 75.65 | 78.07 | **80.73** | 28.27 |
| Iris | 73.66 | 77.34 | 77.89 | 37.94 |
| Medverse | 73.17 | 77.14 | 78.10 | 40.67 |
| UniMedSeg | 70.90 | 73.24 | 76.87 | 39.07 |
| WS-ICL | 72.98 | 74.71 | 79.62 | 38.68 |
| UniverSeg | 55.96 | 73.46 | 54.80 | 49.94 |
| **LeSANet** | **77.45** | **83.08** | 78.69 | **25.75** |

#### AutoPET-PSMA

| Method | Dice ↑ | PPV ↑ | Sensitivity ↑ | HD95 ↓ |
| --- | ---: | ---: | ---: | ---: |
| nnU-Net | 46.64 | 59.13 | 48.70 | 71.69 |
| MedFormer | 66.51 | 72.67 | **70.68** | 29.40 |
| SwinUNETR | 66.89 | 73.83 | 68.63 | 26.97 |
| Iris | 61.34 | 72.31 | 61.54 | 36.37 |
| Medverse | 59.70 | 66.59 | 63.64 | 39.49 |
| UniMedSeg | 54.71 | 62.19 | 58.19 | 37.76 |
| WS-ICL | 62.86 | 72.09 | 64.71 | 34.16 |
| UniverSeg | 40.77 | 56.35 | 40.11 | 67.32 |
| **LeSANet** | **68.66** | **76.04** | 70.35 | **23.52** |

LeSANet achieves small-lesion detection rates of **31.2% on FDG** and **72.0% on PSMA**, improving on MedFormer by 10.2 and 7.2 percentage points, respectively.

#### Segmentation comparison

![Segmentation comparison on AutoPET-FDG and AutoPET-PSMA](assets/segmentation_comparison.png)

PET/CT, ground truth (GT), and model predictions on AutoPET-FDG (top two rows) and AutoPET-PSMA (bottom two rows). Segmentation masks are overlaid on CT images; each prediction includes Dice and HD95. [View full-resolution PDF](pdf/分割结果_01_对比实验.pdf).

### Cross-domain generalization

All models use their AutoPET-PSMA source checkpoints **without target-domain fine-tuning**. Deep-FDG and Deep-PSMA are the tracer-specific subsets of DeepPSMA.

| Method | Deep-FDG Dice ↑ | Deep-FDG PPV ↑ | Deep-FDG Sens. ↑ | Deep-FDG HD95 ↓ | Deep-PSMA Dice ↑ | Deep-PSMA PPV ↑ | Deep-PSMA Sens. ↑ | Deep-PSMA HD95 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nnU-Net | 43.82 | 54.31 | 48.39 | 76.59 | 49.47 | 91.59 | 37.66 | 32.24 |
| MedFormer | 52.69 | 68.13 | 53.30 | 50.99 | 57.68 | 93.18 | 44.91 | 22.72 |
| SwinUNETR | 58.36 | 64.37 | 63.40 | 52.31 | 60.45 | 93.68 | 47.66 | 27.86 |
| Iris | 55.33 | **74.45** | 53.41 | 56.01 | 54.64 | 90.08 | 42.19 | 28.05 |
| Medverse | 55.36 | 55.71 | 68.52 | 61.77 | 63.04 | 87.34 | 52.36 | 22.67 |
| UniMedSeg | 59.33 | 68.15 | 61.87 | **43.24** | 59.67 | 91.17 | 47.08 | 16.38 |
| WS-ICL | 51.36 | 52.38 | 64.23 | 77.19 | 60.52 | 89.20 | 48.80 | 24.29 |
| UniverSeg | 38.08 | 57.56 | 37.44 | 70.34 | 43.46 | **94.46** | 30.09 | 29.43 |
| **LeSANet** | **61.94** | 67.58 | **69.33** | 47.71 | **67.32** | 93.07 | **54.15** | **13.96** |

### Few-shot cross-domain adaptation

Models are initialized from AutoPET-PSMA checkpoints and fine-tuned for 20 epochs. All comparison methods use five labeled target-domain samples; LeSANet is evaluated with both one and five. Fine-tuning samples are distinct from the two annotated supports used for in-context inference.

| Method | Target fine-tuning samples | Deep-FDG Dice ↑ | Deep-PSMA Dice ↑ |
| --- | ---: | ---: | ---: |
| nnU-Net | 5 | 50.10 | 59.38 |
| MedFormer | 5 | 55.35 | 70.94 |
| SwinUNETR | 5 | 57.86 | 74.23 |
| Iris | 5 | 56.77 | 67.16 |
| Medverse | 5 | 55.30 | 71.99 |
| UniMedSeg | 5 | 59.33 | 69.68 |
| WS-ICL | 5 | 52.48 | 72.37 |
| UniverSeg | 5 | 38.08 | 53.64 |
| **LeSANet** | **1** | 66.57 | 74.76 |
| **LeSANet** | **5** | **67.24** | **76.06** |

![Cross-domain segmentation after few-shot fine-tuning](assets/cross_domain_segmentation.png)

Cross-domain segmentation examples. LeSANet(1) and LeSANet(5) use one and five target-domain fine-tuning samples; the other methods use five. Yellow masks highlight the best-performing predictions in each row, including ties. [View full-resolution PDF](pdf/分割结果_02_跨域实验.pdf).

### Component ablation

Base contains the Prototype Matching Module (PMM). Cycle, DS, SRW, and RPS denote four-cycle lesion sampling, deep supervision, support reliability weighting, and reverse prototype supervision.

| Configuration | AutoPET-FDG Dice ↑ | AutoPET-PSMA Dice ↑ |
| --- | ---: | ---: |
| Base | 74.54 | 59.65 |
| Base + Cycle | 75.30 | 62.59 |
| Base + DS | 75.84 | 63.41 |
| Base + SRW | 76.06 | 63.65 |
| Base + RPS | 76.03 | 64.51 |
| Base + SRW + RPS | 76.36 | 66.03 |
| **LeSANet (all components)** | **77.45** | **68.66** |

![Segmentation comparison across LeSANet component configurations](assets/ablation_segmentation.png)

Segmentation examples for the full model and component variants, with Dice and HD95 beneath each prediction. [View full-resolution PDF](pdf/分割结果_03_消融实验.pdf).

## Installation

```bash
git clone https://github.com/wuchangw/LeSANet.git
cd LeSANet
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Dependencies are PyTorch, NumPy, SciPy, and `dynamic-network-architectures`. Install a PyTorch build compatible with your hardware. Dependency versions were not locked in the supplied source, so this release does not specify a validated version matrix. A CUDA GPU is recommended for native-resolution 3D execution; required memory depends on execution mode and hardware.

## Input and output

Run examples from the repository root so the original flat-module imports resolve.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `query` | `[1, 2, 96, 96, 96]` | One query patch, channels ordered **CT, PET** |
| `support_images` | `[1, 2, 2, 96, 96, 96]` | Batch, two supports, CT/PET channels, spatial axes |
| `support_masks` | `[1, 2, 1, 96, 96, 96]` | Binary foreground masks for the two supports |
| output logits | `[1, 1, 96, 96, 96]` | Query foreground logits |

Image tensors should be floating point; masks should contain 0/1 values. All inputs must share the model's device. Preprocess and align image/mask grids before calling the model. The paper aligns CT and PET to the native annotation grid, standardizes orientation, preserves voxel spacing when cropping, and independently Z-score normalizes each modality within each patch using nonzero-voxel statistics. The model does not perform these operations internally.

## Repository layout

```text
LeSANet/
├── lesanet.py                       # Public model factory and checkpoint loader
├── models/
│   ├── lesanet.py                   # Complete LeSANet and component variants
│   ├── prototype_matching.py        # Prototype Matching Module (PMM)
│   ├── support_reliability.py       # Support Reliability Weighting (SRW)
│   ├── reverse_supervision.py       # Reverse Prototype Supervision (RPS)
│   ├── deep_supervision.py          # Deep Supervision (DS) head and backbone
│   ├── encoder_decoder.py          # Shared PET/CT encoder-decoder
│   ├── prototype_decoder.py        # Prototype-conditioned decoding
│   ├── feature_fusion.py           # Context, detail, and support fusion
│   ├── support_conditioning.py     # Support conditioning layers
│   ├── lesion_refinement.py        # Lesion-candidate refinement
│   ├── residual_refinement.py      # Native-resolution residual backbone
│   └── native_prototype_context.py # Native-grid context variants
├── requirements.txt
├── tests/                          # Component behavior and gradient checks
├── assets/                         # Architecture and segmentation previews
└── pdf/                            # Original figure PDFs
```

### Module names

| Paper component | Python class | Module |
| --- | --- | --- |
| LeSANet | `LeSANet` | `models/lesanet.py` |
| Prototype Matching Module (PMM) | `PrototypeMatchingModule` | `models/prototype_matching.py` |
| Support Reliability Weighting (SRW) | `SupportReliabilityWeighting` | `models/support_reliability.py` |
| Reverse Prototype Supervision (RPS) | `ReversePrototypeSupervision` | `models/reverse_supervision.py` |
| Deep Supervision (DS) | `DeepSupervisionHead` | `models/deep_supervision.py` |

The public factory remains `from lesanet import build_model`. PMM, SRW, and RPS
are called by the complete model; the DS head projects decoder features for
auxiliary supervision. Existing state-dictionary keys and configuration identifiers
are retained for checkpoint compatibility. Cycle sampling belongs to the data
pipeline and is not represented as a network layer.
