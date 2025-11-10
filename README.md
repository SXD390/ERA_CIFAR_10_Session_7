# CIFAR-10 — C1→C2→C3→C4 (Dilations + Depthwise) with GAP

> A compact CNN that reaches **89.11%** test accuracy on CIFAR-10 in **30 epochs** using **dilated** and **depthwise-separable** convolutions, no max-pooling (final downsample via stride-2 conv), and **Albumentations**.

---

## 1) Model Architecture (exact stack)

```text
Input  : 3×32×32
┌─ C1 ────────────────────────────────────────────────────────────────┐
│ Conv 3×3, 3→24, s=1, d=1, BN, ReLU                                  │
│ Conv 3×3, 24→24, s=1, d=2, BN, ReLU        ← Dilated (rate=2)       │
└──────────────────────────────────────────────────────────────────────┘  → 24×32×32

┌─ C2 ────────────────────────────────────────────────────────────────┐
│ Depthwise 3×3, 24→24, s=1, d=1, groups=24, BN, ReLU                 │
│ Pointwise 1×1, 24→32, BN, ReLU          ← Depthwise-Separable block │
│ Conv 3×3, 32→32, s=1, d=1, BN, ReLU                                  │
│ Conv 3×3, 32→32, s=1, d=1, BN, ReLU                                  │
└──────────────────────────────────────────────────────────────────────┘  → 32×32×32

┌─ C3 ────────────────────────────────────────────────────────────────┐
│ Conv 3×3, 32→32, s=1, d=1, BN, ReLU                                  │
│ Conv 3×3, 32→48, s=1, d=4, BN, ReLU      ← Dilated (rate=4)         │
└──────────────────────────────────────────────────────────────────────┘  → 48×32×32

┌─ C4 ────────────────────────────────────────────────────────────────┐
│ Conv 3×3, 48→48, s=1, d=1, BN, ReLU                                  │
│ Conv 3×3, 48→64, s=1, d=8, BN, ReLU      ← Dilated (rate=8)         │
│ Conv 3×3, 64→64, s=1, d=1, BN, ReLU                                  │
│ Conv 3×3, 64→64, s=2, d=1, BN, ReLU      ← Downsample (no maxpool)  │
└──────────────────────────────────────────────────────────────────────┘  → 64×16×16

GAP (AdaptiveAvgPool2d(1)) → 64×1×1
Head: Conv 1×1, 64→10 → Flatten → logits(10)
```

* **Total parameters:** **172,016**
* **Effective receptive field:** **≈45** (>44 target)
* **Design notes:** large RF via dilations (2/4/8), parameter-efficient C2 via depthwise-separable conv, stride-2 conv replaces pooling, GAP head minimizes classifier params.

---

## 2) Evidence — Layer-by-Layer Summary (from `summary_utils.model_summary`)

```
Layer                 Type                Output shape                    Params     Trainable
----------------------------------------------------------------------------------------------
c1a.conv              Conv2d              (1, 24, 32, 32)                    648           648
c1a.bn                BatchNorm2d         (1, 24, 32, 32)                     48            48
c1a.act               ReLU                (1, 24, 32, 32)                      0             0
c1b.conv              Conv2d              (1, 24, 32, 32)                  5,184         5,184
c1b.bn                BatchNorm2d         (1, 24, 32, 32)                     48            48
c1b.act               ReLU                (1, 24, 32, 32)                      0             0
c2a.dw.conv           Conv2d              (1, 24, 32, 32)                    216           216
c2a.dw.bn             BatchNorm2d         (1, 24, 32, 32)                     48            48
c2a.dw.act            ReLU                (1, 24, 32, 32)                      0             0
c2a.pw.conv           Conv2d              (1, 32, 32, 32)                    768           768
c2a.pw.bn             BatchNorm2d         (1, 32, 32, 32)                     64            64
c2a.pw.act            ReLU                (1, 32, 32, 32)                      0             0
c2b.conv              Conv2d              (1, 32, 32, 32)                  9,216         9,216
c2b.bn                BatchNorm2d         (1, 32, 32, 32)                     64            64
c2b.act               ReLU                (1, 32, 32, 32)                      0             0
c2c.conv              Conv2d              (1, 32, 32, 32)                  9,216         9,216
c2c.bn                BatchNorm2d         (1, 32, 32, 32)                     64            64
c2c.act               ReLU                (1, 32, 32, 32)                      0             0
c3a.conv              Conv2d              (1, 32, 32, 32)                  9,216         9,216
c3a.bn                BatchNorm2d         (1, 32, 32, 32)                     64            64
c3a.act               ReLU                (1, 32, 32, 32)                      0             0
c3b.conv              Conv2d              (1, 48, 32, 32)                 13,824        13,824
c3b.bn                BatchNorm2d         (1, 48, 32, 32)                     96            96
c3b.act               ReLU                (1, 48, 32, 32)                      0             0
c4a.conv              Conv2d              (1, 48, 32, 32)                 20,736        20,736
c4a.bn                BatchNorm2d         (1, 48, 32, 32)                     96            96
c4a.act               ReLU                (1, 48, 32, 32)                      0             0
c4b.conv              Conv2d              (1, 64, 32, 32)                 27,648        27,648
c4b.bn                BatchNorm2d         (1, 64, 32, 32)                    128           128
c4b.act               ReLU                (1, 64, 32, 32)                      0             0
c4c.conv              Conv2d              (1, 64, 32, 32)                 36,864        36,864
c4c.bn                BatchNorm2d         (1, 64, 32, 32)                    128           128
c4c.act               ReLU                (1, 64, 32, 32)                      0             0
c4d.conv              Conv2d              (1, 64, 16, 16)                 36,864        36,864
c4d.bn                BatchNorm2d         (1, 64, 16, 16)                    128           128
c4d.act               ReLU                (1, 64, 16, 16)                      0             0
gap                   AdaptiveAvgPool2d   (1, 64, 1, 1)                        0             0
head                  Conv2d              (1, 10, 1, 1)                      640           640
----------------------------------------------------------------------------------------------
Total                                                                    172,016       172,016
```

---

## 3) Evidence — Training Metrics 
---

### 📊 Training Progress

| **Epoch** | **Train Loss** | **Train Acc (%)** | **Test Loss** | **Test Acc (%)** |
| :-------: | :------------: | :---------------: | :-----------: | :--------------: |
|     1     |     1.4690     |       45.36       |     1.3371    |       53.49      |
|     2     |     1.0965     |       60.57       |     1.1905    |       58.87      |
|     3     |     0.9474     |       66.55       |     1.2656    |       57.66      |
|     4     |     0.8664     |       69.79       |     1.1064    |       62.50      |
|     5     |     0.8299     |       70.95       |     1.2106    |       62.44      |
|     6     |     0.8013     |       72.34       |     1.5693    |       49.08      |
|     7     |     0.7748     |       73.15       |     1.5751    |       57.24      |
|     8     |     0.7582     |       73.90       |     1.8663    |       48.45      |
|     9     |     0.7461     |       74.20       |     1.3132    |       60.18      |
|     10    |     0.7275     |       74.94       |     1.6729    |       44.93      |
|     11    |     0.7198     |       75.13       |     1.1342    |       63.89      |
|     12    |     0.7081     |       75.48       |     1.2489    |       61.97      |
|     13    |     0.7012     |       76.00       |     0.8584    |       71.30      |
|     14    |     0.6873     |       76.38       |     1.3926    |       50.50      |
|     15    |     0.6815     |       76.34       |     1.1043    |       64.42      |
|     16    |     0.6676     |       77.03       |     1.1145    |       64.95      |
|     17    |     0.6595     |       77.28       |     1.1223    |       63.44      |
|     18    |     0.6446     |       77.77       |     0.8673    |       70.88      |
|     19    |     0.6340     |       78.18       |     1.0342    |       65.63      |
|     20    |     0.6058     |       79.25       |     1.0035    |       68.35      |
|     21    |     0.5945     |       79.50       |     0.6472    |       78.15      |
|     22    |     0.5731     |       80.18       |     0.6703    |       77.15      |
|     23    |     0.5476     |       81.27       |     0.6248    |       78.98      |
|     24    |     0.5193     |       82.11       |     0.5975    |       79.42      |
|     25    |     0.4838     |       83.30       |     0.5248    |       82.21      |
|     26    |     0.4447     |       84.70       |     0.4812    |       83.83      |
|     27    |     0.3934     |       86.48       |     0.3942    |       86.56      |
|     28    |     0.3476     |       88.11       |     0.3679    |       87.23      |
|     29    |     0.3049     |       89.50       |     0.3438    |       88.25      |
|     30    |     0.2818     |       90.31       |     0.3208    |     **89.11**    |

> **Best Test Accuracy = 89.11 % (achieved at Epoch 30)**

---

## 4) Data & Augmentations (Albumentations)

```python
A.HorizontalFlip(p=0.5)
A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=10, p=0.9, border_mode=cv2.BORDER_REFLECT_101)
A.CoarseDropout(  # version-compatible in code; falls back to Cutout if needed
  max_holes=1, max_height=16, max_width=16,
  min_holes=1, min_height=16, min_width=16,
  fill_value=(int(0.4914*255), int(0.4822*255), int(0.4465*255)), mask_fill_value=None, p=0.5
)
A.Normalize(mean=(0.4914,0.4822,0.4465), std=(0.2470,0.2435,0.2616))
ToTensorV2()
```

* **Why:** HFlip + SSR improve invariance to viewpoint/scale/rotation; 16×16 CoarseDropout regularizes by occluding parts of the object.

---

## 5) Training Setup (for reproducibility)

* **Optimizer:** `SGD(lr=0.4, momentum=0.9, nesterov=True, weight_decay=5e-4)`
* **Scheduler:** `OneCycleLR(max_lr=0.4, epochs=30, steps_per_epoch=len(train_loader))`
* **Batch size:** 128
* **Precision:** CUDA AMP (if CUDA); **MPS/CPU** → FP32
* **Device:** Apple Silicon **MPS** (your run)

**Run:**

```bash
python -m train.py --epochs 30 --batch_size 128 --lr 0.4 --weight_decay 5e-4 --data_root ./data
```

---

## 6) What makes this model work

* **Receptive Field (~45)** via **dilations** (2, 4, 8) while **retaining resolution** till late.
* **Depthwise-Separable** block (C2) cuts params substantially with minimal accuracy loss.
* **No MaxPool:** final downsampling is **learned** (stride-2 conv), preserving detail longer.
* **GAP + 1×1 head:** small, regularized classifier (<1k params).

---

### Files of interest

* `model.py` — architecture (C1–C4 + GAP + head)
* `data.py` — Albumentations pipeline & MPS-safe DataLoader
* `train.py` — OneCycleLR, Nesterov SGD, per-epoch logging
* `training_log.txt` — **proof**: per-epoch metrics + best accuracy

---

