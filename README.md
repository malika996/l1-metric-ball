# Fast Local Graph Clustering via l1 Diffusion

## Install

```
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Also requires Python 3 with `scikit-learn` (handled automatically via `Conda.jl` unless you configure your own Python).

`WFD/` and `SLQ/` are baseline implementations from prior work, included
in this repository:
- SLQ: Meng Liu and David F. Gleich. Strongly local p-norm-cut algorithms for semi-supervised learning and local graph clustering.NeurIPS, 2020. (github.com/MengLiuPurdue/SLQ)
- WFD: Shenghao Yang and Kimon Fountoulakis. Weighted flow diffusion for local graph clustering with node attributes: an algorithm and statistical guarantees. ICML, 2023. (github.com/s-h-yang/WFD)

## Run one of these to get:

**Main F1 / runtime comparison**
```
julia --project=. experiments/run_comparison_main.jl --dataset data/real_world/cora --output results/cora
```
This does **not** include SLQ. The paper's main tables use the **unweighted** SLQ result, which is only produced by the SLQ ablation script below — run it too to get the full main-paper comparison.

**Structural-term ablation**
```
julia --project=. experiments/run_comparison_ablation_structural_term.jl --dataset data/real_world/cora --output results/cora
```

**SLQ weighted vs. unweighted comparison**
```
julia --project=. experiments/run_comparison_ablation_slq.jl --dataset data/real_world/cora --output results/cora
```
The unweighted result here is the SLQ value reported in the main paper's tables.

**Target-size misestimation robustness**
```
julia --project=. experiments/run_comparison_ablation_size_corruption.jl --dataset data/real_world/cora --output results/cora
```

Each writes an HDF5 file to `results/`. Common options: `--num_trials`
(100), `--num_seeds` (100), `--num_pseudo` (100), `--seed` (0),
`--target_start` (1), `--target_end` (0 = last class).

To run any script across all ten datasets:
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

`adj.txt` and `labels.txt` for all ten datasets are included under `data/real_world/<name>/`. Node attribute matrices are included directly for Cora, CiteSeer, Amazon Photo, and Amazon Computers.

For the remaining six, `attributes.txt` must be obtained separately
(too large for git) and placed in the corresponding `data/real_world/<name>/` folder:

- Pubmed, Coauthor CS, Coauthor Physics: from the supplementary
  material (.zip) of Back de Luca, Fountoulakis, and Yang, "Local
  Graph Clustering with Noisy Labels" (ICLR 2024),
  https://openreview.net/forum?id=89A5c6enfc
- Deezer Europe: https://snap.stanford.edu/data/feather-deezer-social.html
- GitHub Social: https://snap.stanford.edu/data/github-social.html
- OGBN-arxiv: https://ogb.stanford.edu/docs/nodeprop/