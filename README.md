# GNN Mixture of Experts for Segment-Level Travel Time Prediction


Implementation and evaluation of Graph Neural Network (GNN) models and a LightGBM baseline for segment-level travel time prediction in last-mile delivery.



![MoE Architecture](assets/Fixed_soft_MoE.jpeg)


## Dataset
* [LaDe-D Shanghai](https://huggingface.co/datasets/Cainiao-AI/LaDe/blob/main/delivery/delivery_sh.csv)



## Models

* **LightGBM** – Gradient boosting baseline trained on tabular features; also used for segment difficulty labeling.
* **SegGAT** – Graph Attention Network (GAT) for segment-level travel time prediction.
* **HierGAT** – Hierarchical GAT architecture that aggregates route-level information for segment-level prediction.
* **FixedGMoE** – Mixture of Experts model with an oracle gate that assigns segments to experts based on difficulty labels.
* **SoftGMoE** – Mixture of Experts model with a learned gate that dynamically assigns segments to experts.
* **StratGMoE** – Mixture of Experts model where each expert is trained only on a specific difficulty stratum and selected through hard gating.

## Requirements

```bash

pip install torch torch-geometric numpy pandas scikit-learn lightgbm tqdm

```




