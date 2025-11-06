# HRM Pixel Art Converter

Implementation of a Hierarchical Reasoning Model (HRM) for converting images to pixel art.

Based on the paper: ["Hierarchical Reasoning Model"](https://arxiv.org/abs/2506.21734v3) (Guan Wang et al., 2025)

## Architecture

The model combines:

1. **CNN Autoencoder** for patch encoding/decoding:
   - Input: 20×20px patches with overlap (to handle boundaries)
   - Encoder: 20×20×3 → 10×10×16 → 8×8×12 → 768 features
   - Position embedding: +32 dimensions (X, Y coordinates)
   - Total patch embedding: 800 dimensions
   - Decoder: 800 → 16×16×3 (output patch without overlap)

2. **HRM** for sequence-to-sequence reasoning:
   - Low-frequency (LF) module: 12 transformer layers, fast detailed processing
   - High-frequency (HF) module: 12 transformer layers, slow abstract reasoning
   - MLP ratio: 2
   - Hierarchical convergence mechanism
   - Deep supervision training

## Features

- ✅ Multi-device support: CPU, CUDA, DirectML (Windows)
- ✅ Patch-based processing with overlap handling
- ✅ Hierarchical reasoning with recurrent transformers
- ✅ Deep supervision training (1-step gradient approximation)
- ✅ Position-aware patch encoding
- ✅ Modern architecture: RMSNorm, AdamW optimizer

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# For DirectML support on Windows (optional)
pip install torch-directml
```

## Dataset Preparation

Organize your dataset as follows:

```
data/
├── train/
│   ├── input/
│   │   ├── img1.png
│   │   ├── img2.png
│   │   └── ...
│   └── target/
│       ├── img1.png
│       ├── img2.png
│       └── ...
└── val/
    ├── input/
    │   └── ...
    └── target/
        └── ...
```

- `input/`: Original images
- `target/`: Corresponding pixel art images (same filenames)

## Training

### Basic Training

```bash
python train.py \
    --train-path data/train \
    --val-path data/val \
    --epochs 100 \
    --batch-size 16 \
    --lr 1e-4 \
    --device auto
```

### Resume from Checkpoint

```bash
python train.py \
    --train-path data/train \
    --val-path data/val \
    --resume checkpoints/checkpoint_epoch_50.pt \
    --epochs 100
```

### Device Selection

```bash
# Automatic device selection (CUDA > DirectML > CPU)
python train.py --device auto

# Force CPU
python train.py --device cpu

# Force CUDA (if available)
python train.py --device cuda

# Force DirectML (Windows, if available)
python train.py --device directml
```

## Inference

Convert an image to pixel art:

```bash
python inference.py \
    input.png \
    output.png \
    --checkpoint checkpoints/best_model.pt \
    --device auto \
    --size 256
```

## Configuration

Edit `config.py` to customize:

- **Patch sizes** (16×16 output, 20×20 with overlap)
- **CNN architecture** (channels, layers)
- **HRM parameters** (num layers, MLP ratio, attention heads)
- **Training settings** (batch size, learning rate, epochs)
- **Deep supervision** (number of segments)

## Model Architecture Details

### Autoencoder

```
Encoder:
  Input: (B, 3, 20, 20)
  ├── Conv2d(3 → 16, k=3, s=2, p=1) → (B, 16, 10, 10)
  ├── BatchNorm + ReLU
  ├── Conv2d(16 → 12, k=3, s=1, p=1) → (B, 12, 10, 10)
  ├── BatchNorm + ReLU
  ├── Center crop to 8×8 → (B, 12, 8, 8)
  ├── Flatten → (B, 768)
  └── + Position embedding (32) → (B, 800)

Decoder:
  Input: (B, 800)
  ├── Linear projection → (B, 768)
  ├── Reshape → (B, 12, 8, 8)
  ├── ConvTranspose2d(12 → 16, k=4, s=2, p=1) → (B, 16, 16, 16)
  ├── BatchNorm + ReLU
  ├── Conv2d(16 → 3, k=3, s=1, p=1) → (B, 3, 16, 16)
  └── Sigmoid
```

### HRM

```
Input Network:
  Linear(800 → 800) + GELU + RMSNorm

Low-Level Module (12 layers):
  TransformerBlock × 12
  ├── RMSNorm
  ├── MultiHeadAttention (8 heads)
  ├── Residual connection
  ├── RMSNorm
  ├── MLP (800 → 1600 → 800, GELU)
  └── Residual connection

High-Level Module (12 layers):
  TransformerBlock × 12 (same architecture)

Output Network:
  Linear(800 → 800) + GELU + RMSNorm + Linear(800 → 800)
```

## Training Details

### Deep Supervision

Following the HRM paper, we use deep supervision where:
1. Multiple forward passes (segments) are executed
2. Each segment applies supervision
3. States are detached between segments
4. This provides more frequent feedback to the H-module

### Gradient Approximation

We use a 1-step gradient approximation instead of full BPTT:
- O(1) memory complexity (vs O(T) for BPTT)
- Only the last step of each module requires gradients
- More biologically plausible
- Maintains training stability

### Hierarchical Convergence

- Low-level module: Updates every timestep (fast computations)
- High-level module: Updates every T timesteps (slow reasoning)
- L-module converges to local equilibrium during each H-cycle
- H-module provides abstract context that "resets" L-module

## Performance Tips

1. **Start with autoencoder pre-training**:
   ```python
   # In training script, you can pre-train autoencoder first
   loss = model.train_autoencoder(image)
   ```

2. **Adjust image size** based on your GPU memory:
   - 256×256: ~4GB VRAM
   - 512×512: ~16GB VRAM

3. **Use mixed precision training** for faster training

4. **Gradient clipping** for stability

## Citation

If you use this implementation, please cite the original HRM paper:

```bibtex
@article{wang2025hierarchical,
  title={Hierarchical Reasoning Model},
  author={Wang, Guan and Li, Jin and Sun, Yuhao and Chen, Xing and Liu, Changling and Wu, Yue and Lu, Meng and Song, Sen and Yadkori, Yasin Abbasi},
  journal={arXiv preprint arXiv:2506.21734},
  year={2025}
}
```

## Notes

- The model uses 16×16px patches as suggested by research showing this is optimal
- Overlap handling prevents boundary artifacts
- Position embeddings help the model understand spatial relationships
- The hierarchical structure enables deep reasoning while maintaining training stability
