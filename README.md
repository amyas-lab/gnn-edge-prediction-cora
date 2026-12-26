# Citation Link Prediction on Cora: GNN vs DNN

Given two scientific papers, does one cite the other? This project compares a plain neural network that reads only
the papers' **words** (DNN) with a graph neural network that also reads the **citation graph** (GNN). The GNN is a
two-layer GraphSAGE written from scratch in TensorFlow.

*Deep learning course assignment. Everything is in one notebook:
[`gnn_edge_prediction_cora.ipynb`](gnn_edge_prediction_cora.ipynb).*

**Results** (test set, mean ± standard deviation over 5 random splits):

| Model | Parameters | ROC-AUC | Average precision | F1 |
|---|---|---|---|---|
| DNN | 200,129 | 0.9415 ± 0.0031 | 0.9371 ± 0.0065 | 0.8718 ± 0.0059 |
| DNN (wide) | 382,885 | 0.9446 ± 0.0034 | 0.9402 ± 0.0070 | 0.8708 ± 0.0096 |
| **GNN** | 391,745 | **0.9563 ± 0.0051** | **0.9546 ± 0.0073** | **0.8873 ± 0.0070** |

**Highlights:**

- **A controlled comparison.** Both models share the decoder, loss, optimizer and data. A wider DNN checks that the
  GNN does not win only because it is bigger.
- **Hiding target edges.** Masking 30% of the training edges at each epoch raises the GNN's ROC-AUC from
  **0.863 to 0.956**. Without it, the GNN is worse than the DNN.
- **Knowing when a graph helps.** The GNN wins when both papers have a known neighbour, and loses slightly when one
  has none.

---

## Contents

1. [How to run](#1-how-to-run)
2. [Concepts](#2-concepts)
3. [Data and problem formulation](#3-data-and-problem-formulation)
4. [Architecture](#4-architecture)
5. [Training setup](#5-training-setup)
6. [Results](#6-results)
7. [Improving the model](#7-improving-the-model)
8. [Discussion](#8-discussion)
9. [References](#9-references)

---

## 1. How to run

No GPU is needed: one training epoch takes less than 0.1 s on a CPU. The notebook trains more than 20 models in
total, so allow about 5 minutes for a full run (tested on a CPU with these requirements).

### Google Colab

Open the notebook in Colab and choose **Runtime → Run all**:
[**Open in Colab**](https://colab.research.google.com/github/amyas-lab/gnn-edge-prediction-cora/blob/main/gnn_edge_prediction_cora.ipynb).

### Local

```bash
git clone https://github.com/amyas-lab/gnn-edge-prediction-cora.git
cd gnn-edge-prediction-cora

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook gnn_edge_prediction_cora.ipynb
```

Before running locally, change the data folder in the *Dataset download* cell, because `/content` exists only on
Colab:

```python
dataset_dir = "cora_dataset"
```

Cora downloads automatically. If the original server is down, the notebook uses a GitHub mirror.

## 2. Concepts

| Term | Meaning |
|---|---|
| **Graph** | Nodes joined by edges. Here a node is a paper and an edge is a citation. |
| **Edge (link) prediction** | Estimating whether an edge exists between two given nodes. |
| **Embedding** | A short list of numbers that represents a paper (64 numbers here). |
| **Message passing** | Each node updates its embedding using those of its neighbours. This is the core of a GNN. |
| **Homophily** | Linked nodes tend to be similar, for example papers on the same topic. |
| **Negative sampling** | Picking random unlinked pairs as examples of "no edge". |
| **ROC-AUC** | The probability that a real edge scores higher than a non-edge: 0.5 is random, 1.0 is perfect. |

**The intuition.** To guess whether two people know each other, you can compare their interests (DNN), or also look at
who their friends are (GNN).

## 3. Data and problem formulation

Cora has 2,708 papers. Each is described by 1,433 word indicators (present or absent) and belongs to one of 7 topics.

| Property | Value |
|---|---|
| Unique undirected edges | 5,278 (from 5,429 citations) |
| Graph density | 0.144% of all possible pairs |
| Neighbours per paper | mean 3.90, median 3, maximum 168 |
| Edges joining papers of the same topic | 81.0% (18.0% expected by chance) |

Edge prediction becomes **binary classification of pairs**: real links are 1 and random unlinked pairs are 0.

- **Undirected edges.** Merging A→B with B→A prevents the same link from appearing in both train and test.
- **Balanced negatives (1:1).** With every pair included, always answering "no edge" would score 99.86% accuracy and
  teach nothing. Training negatives are redrawn at each epoch.
- **Split 85 / 5 / 10%** for train, validation and test. Validation and test edges never enter the GNN's graph.

## 4. Architecture

```mermaid
flowchart LR
    W[Words of the papers<br/>1,433 features] --> D1
    W --> G1
    subgraph DNN encoder
        D1[Dense 128, ReLU] --> D2[Dense 64]
    end
    subgraph GNN encoder
        G1[GraphSAGE 128, ReLU] --> G2[GraphSAGE 64]
    end
    A[Training citations] --> G1 & G2
    D2 --> P[Embeddings z_u, z_v]
    G2 --> P
    P --> DEC["Decoder: [z_u · z_v, |z_u − z_v|]<br/>Dense 64, ReLU → 1 score"]
    DEC --> O[Probability of a citation]
```

The two encoders are trained as separate models, each with its own copy of the decoder.

**The GraphSAGE layer** combines a paper's own vector with the average of its neighbours' vectors:

> h_v(new) = W_self · h_v + W_neigh · mean(h_u for every neighbour u of v)

Where:

- h_v is the current vector of paper v;
- W_self and W_neigh are learned weight matrices, one for the paper itself and one for its neighbours.

A small example with one number per paper: if h_v = 2, the neighbours are 4 and 6, W_self = 1 and W_neigh = 0.5, then
h_v(new) = 1 · 2 + 0.5 · 5 = 4.5.

After two layers, an embedding contains information from papers up to two citations away. **Without the neighbour term,
the GNN becomes exactly the DNN**, so the comparison isolates the value of the graph.

**The decoder** uses the element-wise product and the absolute difference of the two embeddings. Both are symmetric,
so score(u, v) = score(v, u).

## 5. Training setup

| Item | Value |
|---|---|
| Loss, optimizer | Binary cross-entropy, Adam with learning rate 0.003 |
| Dropout | 0.5 |
| Epochs | At most 500, early stopping on validation ROC-AUC (patience 50) |
| Hidden training edges (GNN only) | 30%, redrawn at each epoch |
| Threshold for accuracy, precision, recall and F1 | Best F1 on the validation set |

## 6. Results

### One split (seed 42)

| Model | ROC-AUC | Average precision | Accuracy | Precision | Recall | F1 | Best epoch |
|---|---|---|---|---|---|---|---|
| DNN | 0.9539 | 0.9555 | 0.8795 | 0.8448 | 0.9298 | 0.8853 | 424 |
| GNN | 0.9593 | 0.9575 | 0.8890 | 0.8674 | 0.9184 | 0.8922 | 216 |

![Training loss, validation ROC-AUC, test ROC curve and precision-recall curve](assets/results.png)

The gap here is only about 0.005. With about 1,000 test pairs, a single split can be lucky, so the conclusions rely on
the five-split tables below.

### Five splits

One split means one full run with its own seed (0 to 4). The seed changes how the edges are divided into train,
validation and test, which negative pairs are drawn, and the initial weights. Within a seed, all models use the same
split.

**Test ROC-AUC for each split:**

| Seed | DNN | DNN (wide) | GNN | GNN − DNN |
|---|---|---|---|---|
| 0 | 0.9371 | 0.9393 | **0.9547** | +0.0176 |
| 1 | 0.9450 | 0.9442 | **0.9574** | +0.0124 |
| 2 | 0.9420 | 0.9445 | **0.9619** | +0.0199 |
| 3 | 0.9437 | 0.9483 | **0.9590** | +0.0153 |
| 4 | 0.9399 | 0.9468 | **0.9485** | +0.0086 |
| **Mean** | 0.9415 | 0.9446 | **0.9563** | +0.0148 |
| **Standard deviation** | 0.0031 | 0.0034 | 0.0051 | |

**All metrics, mean ± standard deviation over the five splits:**

| Metric | DNN | DNN (wide) | GNN |
|---|---|---|---|
| ROC-AUC | 0.9415 ± 0.0031 | 0.9446 ± 0.0034 | **0.9563 ± 0.0051** |
| Average precision | 0.9371 ± 0.0065 | 0.9402 ± 0.0070 | **0.9546 ± 0.0073** |
| Accuracy | 0.8679 ± 0.0091 | 0.8713 ± 0.0067 | **0.8841 ± 0.0094** |
| Precision | 0.8492 ± 0.0335 | **0.8737 ± 0.0111** | 0.8648 ± 0.0259 |
| Recall | 0.8975 ± 0.0301 | 0.8687 ± 0.0282 | **0.9120 ± 0.0195** |
| F1 | 0.8718 ± 0.0059 | 0.8708 ± 0.0096 | **0.8873 ± 0.0070** |

**What the tables show:**

- The GNN has the highest ROC-AUC in **all 5 splits**.
- The remaining error (1 − AUC) falls from 0.0585 to 0.0437, about **25% less** than the DNN.
- Model size does not explain it: nearly doubling the DNN's parameters adds only 0.003.

### Where does the graph help?

Test pairs grouped by the number of training neighbours of the less connected paper:

| Known neighbours | DNN ROC-AUC | GNN ROC-AUC | Difference |
|---|---|---|---|
| 0 | **0.9007** | 0.8882 | −0.0125 |
| 1 | 0.9374 | **0.9520** | +0.0145 |
| 2–3 | 0.9559 | **0.9699** | +0.0140 |
| 4 or more | 0.9528 | **0.9622** | +0.0094 |

One known neighbour is enough for the GNN to win. With none, there is no message to receive.

## 7. Improving the model

**The main problem: the GNN could see the answer.** If the edge (u, v) is in the graph while the model is asked to
predict (u, v), then u's embedding already contains v's features. The model learns to detect that trace, which does not
exist for test edges.

**The fix:** at each epoch, hide a random 30% of the training edges from the graph and predict those.

| Setting (mean of 5 splits) | Test ROC-AUC | Score given to training edges | Score given to unseen edges |
|---|---|---|---|
| Target edges visible | 0.8631 | 0.9979 | 0.7322 |
| **30% of edges hidden** | **0.9563** | 0.9798 | 0.8520 |

The gap between 0.998 and 0.732 is the sign of the shortcut.

**Other problems and what was done:**

| Problem | Solution |
|---|---|
| Reciprocal citations could leak across the split | Remove duplicates before splitting |
| Non-edges are about 700 times more numerous than edges | Balanced sampling, with ROC-AUC and AP as main metrics |
| 1,433 features but only 4,488 training edges | Dropout 0.5, small layers, early stopping |
| Results vary from split to split | Report mean and standard deviation over 5 splits |

**What I would try next:** harder negatives (such as unlinked papers on the same topic) and a realistic edge ratio.
Random negatives are fairly easy because most random pairs are unrelated, so the scores would drop in that setting.

## 8. Discussion

These are condensed from Section 2 of the notebook.

**How is the problem framed for each model?**
Both answer the same yes/no question on the same pairs. The DNN asks "do these two texts look related?". The GNN asks
"do these two texts *and their surroundings* look related?".

**Why is the DNN already strong, and what does the GNN add?**
Citations mostly join papers on the same topic, and words reveal the topic: linked papers share 3.10 words on average,
against 1.06 for random pairs. The GNN adds evidence the DNN cannot see (papers with different words that cite the same
works), smooths out noisy word lists by averaging neighbours, and reached its best epoch sooner (216 against 424).

**How did Cora's structure shape the GNN?**

- *Homophily (81%)* justifies averaging the neighbours. On a graph where linked nodes differ, this could hurt.
- *47.4% of true test edges share a neighbour*, against 0.8% of non-edges, so two layers are the minimum.
- *Not deeper:* two hops already reach 26.5 papers on average. Many more layers would make all embeddings alike
  (over-smoothing).
- *46.5% of papers have only 1 or 2 training edges*, so a separate weight for the paper's own words matters.
- *Uneven degrees (median 3, maximum 168)* favour the mean over the sum.

**Would it scale to larger graphs?**
The DNN would, using mini-batches. This GNN is trained on the full graph and would need changes:

| Challenge at 1M nodes | Possible solution |
|---|---|
| A dense adjacency matrix needs 4,000 GB | Sparse storage, already used: 0.4 GB for 10M edges |
| All nodes are processed at each step | Neighbour sampling, Cluster-GCN or GraphSAINT |
| Neighbourhoods grow quickly with depth | Few layers and a cap on sampled neighbours |
| About 5 × 10¹¹ candidate pairs | Precompute embeddings, then nearest-neighbour search |
| New papers keep arriving | GraphSAGE can embed new nodes without retraining |

The nearest-neighbour step would also need a dot-product or distance decoder instead of the current one.

## 9. References

- [The Cora dataset](https://graphsandnetworks.com/the-cora-dataset/)
- Hamilton, Ying and Leskovec (2017), [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216) (GraphSAGE)
