# Model Weights Directory

Place your trained model weight artifacts in this directory structure:

```
backend/weights/
├── autoencoder/
│   ├── bottle.pth
│   ├── cable.pth
│   ├── capsule.pth
│   ├── carpet.pth
│   ├── grid.pth
│   ├── hazelnut.pth
│   ├── leather.pth
│   ├── metal_nut.pth
│   ├── pill.pth
│   ├── screw.pth
│   ├── tile.pth
│   ├── toothbrush.pth
│   ├── transistor.pth
│   ├── wood.pth
│   └── zipper.pth
└── patchcore/
    ├── bottle.pth
    ├── cable.pth
    ├── capsule.pth
    ├── carpet.pth
    ├── grid.pth
    ├── hazelnut.pth
    ├── leather.pth
    ├── metal_nut.pth
    ├── pill.pth
    ├── screw.pth
    ├── tile.pth
    ├── toothbrush.pth
    ├── transistor.pth
    ├── wood.pth
    └── zipper.pth
```

### Autoencoder Artifacts:
Should contain a PyTorch checkpoint with `state_dict` or `model_state_dict` matching `ConvAutoencoder`.

### PatchCore Artifacts:
Should contain a PyTorch checkpoint dict with:
- `memory_bank`: Coreset tensor of shape `(N, Feature_Dim)` representing the nominal patch embeddings.
- `threshold` (optional float): Anomaly classification threshold determined during validation.
- `backbone_state_dict` (optional): If custom backbone weights were fine-tuned.
