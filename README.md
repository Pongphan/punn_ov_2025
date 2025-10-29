PUNN for Ov Image Classification

Permutation Unified Neural Networks (PUNN) fuse multiple tile-permuted views of the same microscopy image through parallel CNN branches to perform binary Ov classification. The notebook also benchmarks standard transfer-learning backbones.

What’s here

punn_ov_2025.ipynb — end-to-end data prep, permutation gen/visualization, model training (PUNN + baselines), and evaluation.

Quick start

Open the notebook in Jupyter/Colab.

Set your data paths in the first cells.

Run all cells to train PUNN variants and baselines, then review confusion matrices.

Requirements

Python 3.9+; TensorFlow/Keras, NumPy, scikit-learn, Matplotlib, Pillow/OpenCV.

Method (TL;DR)

Create several grid-permuted versions of each image (plus the original).

Feed each view to a small CNN branch; concatenate features; predict 2 classes.

Results (notebook snapshot)

Some PUNN variants and several baselines reach ~100% on a small balanced test set (n=40). Treat as preliminary; use stronger splits/cross-val.

Notes

Beware of data leakage (prefer subject/slide-level splits).

Try ablations: number/choice of permutations, branch sharing, regularization.
