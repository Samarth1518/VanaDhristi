# VanaDrishti Model Comparison

**Selected Best Model:** `convnext_tiny` (ranked by Test Macro F1)

> **Note:** `Night-Sim Acc` is evaluated using the synthetic `InfraredSim` transform and is **simulated**, not real infrared camera-trap data.

| Model | Params (M) | Size (MB) | Test Acc (%) | Macro F1 (%) | Night-Sim Acc* (%) | CPU Speed (ms/img) |
|---|---:|---:|---:|---:|---:|---:|
| convnext_tiny | 27.83 | 106.21 | 89.60 | 89.63 | 72.40 | 70.74 |
| resnet50 | 23.53 | 90.04 | 84.40 | 84.36 | 73.60 | 76.90 |
| efficientnet_b0 | 4.02 | 15.60 | 78.00 | 77.93 | 69.60 | 37.82 |
