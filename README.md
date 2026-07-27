# Fast Local Graph Clustering via l1 Diffusion

## Install

```
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

`WFD/` and `SLQ/` are baseline implementations from prior work, included in this repository:

- **SLQ** [1]
- **WFD** [2], is a solver used in Back de Luca et al. [3]

## Running experiments

Replace `<dataset_name>` below with any of: `cora`, `citeseer`, `pubmed`, `coauthor_cs`, `coauthor_phy`, `amazon_photo`, `amazon_computers`, `deezer_europe`, `github_social`, `ogbn_arxiv`.

**Main F1 / runtime comparison**
```
julia --project=. experiments/run_comparison_main.jl --dataset data/real_world/<dataset_name> --output results/<dataset_name>
```
This does **not** include SLQ. The paper's main tables use the *unweighted* SLQ result, which only comes from the SLQ ablation script below — run that too if you want the full main-paper comparison.

**Structural-term ablation**
```
julia --project=. experiments/run_comparison_ablation_structural_term.jl --dataset data/real_world/<dataset_name> --output results/<dataset_name>
```

**SLQ: weighted vs. unweighted**
```
julia --project=. experiments/run_comparison_ablation_slq.jl --dataset data/real_world/<dataset_name> --output results/<dataset_name>
```
The unweighted result here is the SLQ value reported in the main paper's tables.

**Target-size misestimation robustness**
```
julia --project=. experiments/run_comparison_ablation_size_corruption.jl --dataset data/real_world/<dataset_name> --output results/<dataset_name>
```

Each script writes an HDF5 file to `results/`. Common options: `--num_trials` (100), `--num_seeds` (100), `--num_pseudo` (100), `--seed` (0), `--target_start` (1), `--target_end` (0 = last class).

**Run any script across all ten datasets:**
```
DATASETS=(cora citeseer pubmed coauthor_cs coauthor_phy amazon_photo amazon_computers deezer_europe github_social ogbn_arxiv)

for d in "${DATASETS[@]}"; do
  julia --project=. experiments/run_comparison_main.jl \
    --dataset "data/real_world/$d" \
    --output "results/$d"
done
```
(swap the script name to run a different experiment)

## Datasets

`adj.txt` and `labels.txt` for all ten datasets are already there, in `data/real_world/<dataset_name>/`. Node attributes (`attributes.txt`) come included for **Cora, CiteSeer, Amazon Photo, and Amazon Computers**.

The other six are too big to store in git. Download `attributes.txt` yourself and drop it into the matching `data/real_world/<dataset_name>/` folder:

- **Pubmed, Coauthor CS, Coauthor Physics** — from the supplementary material of Back de Luca et al. [3]
- **Deezer Europe** — https://snap.stanford.edu/data/feather-deezer-social.html (needs converting)
- **GitHub Social** — https://snap.stanford.edu/data/github-social.html (needs converting)
- **OGBN-arxiv** — https://ogb.stanford.edu/docs/nodeprop/ (needs converting)

## References

[1] Meng Liu and David F. Gleich. *Strongly Local p-Norm-Cut Algorithms for Semi-Supervised Learning and Local Graph Clustering.* NeurIPS, 2020. https://github.com/MengLiuPurdue/SLQ

[2] Shenghao Yang and Kimon Fountoulakis. *Weighted Flow Diffusion for Local Graph Clustering with Node Attributes: An Algorithm and Statistical Guarantees.* ICML, 2023. https://github.com/s-h-yang/WFD

[3] Artur Back de Luca, Kimon Fountoulakis, and Shenghao Yang. *Local Graph Clustering with Noisy Labels.* ICLR, 2024. https://openreview.net/forum?id=89A5c6enfc