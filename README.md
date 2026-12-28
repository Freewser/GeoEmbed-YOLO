# GeoEmbed-YOLO

A continuous casting slab detection algorithm driven by geometric embedding and topological enhancement.

This repository accompanies the manuscript *"A continuous casting slab detection algorithm driven by geometric embedding and topological enhancement"* (Manuscript ID: ASOC-D-26-04711). It provides the core module implementations of GeoEmbed-YOLO and a sample of the self-built continuous casting slab dataset.

## Repository contents

### `core code/`

PyTorch implementations of the proposed modules:

| File | Module |
|---|---|
| `md_sobelnet_2d.py` | 2D Sobel branch of MD-SobelNet |
| `md_sobelnet_3d.py` | 3D Sobel branch of MD-SobelNet |
| `amfcemu.py` | Adaptive Multi-dimensional Feature Contribution Equilibrating Unit (AMFCEU) |
| `bisa.py` | Boundary-Intelligent Self-Attention (BISA) of BLPA |
| `msca.py` | Multi-Scale Convolutional Attention (MSCA) of BLPA |
| `badc.py` | Batch Adaptive Directional Clustering (BADC) |
| `strip_kernel.py` | Directional strip convolution kernel construction |
| `dtau.py` | Dynamic Temporal Response Aggregation Unit (DTAU) |
| `ds_align.py` | DS-Aggregator alignment and merging |
| `mfeu.py` | Multi-Receptive Field Dilated Unit (MFEU) |
| `tdcb.py` | Target-Aware Dynamic Component Balancing loss (TDCB) |

### `slab dataset/`

A **sample** of the self-built continuous casting slab dataset (PNG images):

| Directory | Images |
|---|---|
| `master data/train` | 300 |
| `master data/val` | 100 |
| `master data/test set(a)` | 100 |
| `Test Set(b)` | 25 |

## Model configuration

The reported experiments use the YOLO11 baseline (depth = 0.50, width = 0.25) with the following settings:

| Item | Value |
|---|---|
| Input size | 640 x 640 |
| Epochs | 300 |
| Batch size | 16 |
| Optimizer | SGD (momentum 0.937) |
| Initial learning rate | 0.01 (cosine annealing) |
| Structural regularisation coefficient lambda_str | 0.1 |
| Background coefficient lambda_bg | 0.5 |

The proposed modules are inserted as follows:

| Module | Position |
|---|---|
| MD-SobelNet (2-D/3-D Sobel branches + AMFCEU) | Backbone |
| BLPA (BISA + MSCA) | Backbone |
| DS-Aggregator (DS-Alignment + DTAU + MFEU) | Neck |
| TDCB | Detection head (loss) |

## Dataset and split protocol

The full dataset was collected with six high-definition cameras (1920 x 1080) deployed on a continuous casting production line. The primary dataset contains 3,000 source frames (500 per camera). Adjacent frames from the same recording and repeated views of the same slab were excluded during sampling. The source frames were partitioned at the slab-group level into training, validation, and Test Set (a) at a ratio of 6:2:2, and data augmentation (rotation and cropping) was applied only to the training split, yielding 4,300 training, 600 validation, and 600 Test Set (a) images.

Test Set (b) is an independent supplementary collection of 600 images acquired two weeks after the primary collection with the same six-camera rig, targeting heavy inter-object occlusion and slab-like distractors. The six cameras are mounted at different positions and viewing angles and cover non-overlapping sections of the production line, so each slab is observed by a single camera. Test Set (b) shares no image, no acquisition session, and no slab group with the training, validation, or Test Set (a) partitions.

### Data availability

A representative sample of the dataset (images) is released in this repository: 300 training, 100 validation and 100 Test Set (a) images, and 25 Test Set (b) images. This sample is provided so that the acquisition conditions and the annotation format can be inspected. Due to the uniqueness, scarcity and large volume of continuous casting slab data, and because the steel plant requires that the layout of the production line, the camera positions and the acquisition environment remain confidential, the complete dataset and the corresponding annotation files can be obtained from the corresponding authors under a data use agreement. The acquisition and split protocol described above is the one used in the manuscript.

## Requirements

- Python 3.8+
- PyTorch
- OpenCV (`cv2`)
- NumPy
- Ultralytics YOLO11 (base detector)

## Citation

If you find this work useful, please cite the manuscript:

```
A continuous casting slab detection algorithm driven by geometric embedding and topological enhancement.
```
