using LightGraphs
using DelimitedFiles
using SparseArrays
using MAT
using Random
using JLD2, FileIO
using MatrixNetworks
using Statistics, Printf
 
include("PageRank.jl")
include("SLQ.jl")      # included directly, skips SLQcvx.jl's PyCall self-test
                        # (SLQ.jl already includes common.jl internally, so no
                        # separate include("common.jl") needed here)
 
# CHECK THIS PATH: adjust if WFD/ isn't one level up from here.
include("../WFD/WFD.jl")
include("../WFD/common.jl")
 
# Build the AdjacencyList sweepcut needs, from the same A used for SLQ.graph(A).
function adjlist_from_sparse(A::SparseMatrixCSC)
    n = size(A,1)
    ll = Vector{Vector{Int64}}(undef, n)
    for i in 1:n
        ll[i] = A.rowval[A.colptr[i]:(A.colptr[i+1]-1)]
    end
    degree_vec = [length(l) for l in ll]
    return AdjacencyList(ll, degree_vec, n)
end
 
function eval_slq_facebook_rounding_compare(datasets, ntrials; delta=0.0, eval_labels=[2008.0], q=1.2, min_size=100)
    start_id = 0
    records = Dict()
    for file in datasets
        records[file] = Dict()
        vars = matread(file)
        A = vars["A"]
        A = round.(Int,A)
        A,p = largest_component(A)
        G = SLQ.graph(A)
        labels = vars["local_info"]
 
        G_adj = adjlist_from_sparse(A)
        edge_weight = edge_weights(G_adj, zeros(G_adj.nv, 1), 0.0)   # unweighted: gamma=0.0 -> every edge weight = 1.0
 
        for label in eval_labels
            records[file][label] = []
            truth = findall(labels[p,6] .== label)
            n = length(truth)
            for seed in start_id:(start_id+ntrials-1)
                S = truth[randperm(MersenneTwister(seed),n)[1:max(1,round(Int,0.01*n))]]
                L = SLQ.QHuberLoss(q, delta)
                (x_slq,r,iter) = SLQ.slq_diffusion(G, S, 0.05, 0.005, 0.5, L, max_iters=100000,epsilon=1.0e-8)
 
                cluster_paper, cond_paper = PageRank.round_to_cluster(G, x_slq)
                pr_paper, rc_paper = compute_pr_rc(cluster_paper, truth)
 
                cluster_floor, cond_floor = sweepcut(G_adj, x_slq, edge_weight; min_size=min_size)
                pr_floor, rc_floor = compute_pr_rc(cluster_floor, truth)
 
                if iter >= 100000
                    cond_paper = 1.0
                    cond_floor = 1.0
                end
 
                f1_paper = 2*pr_paper*rc_paper/(pr_paper+rc_paper)
                f1_floor = 2*pr_floor*rc_floor/(pr_floor+rc_floor)
 
                @show file,label,q,[seed,cond_paper,pr_paper,rc_paper,length(cluster_paper)],f1_paper
                @show file,label,q,[seed,cond_floor,pr_floor,rc_floor,length(cluster_floor)],f1_floor
 
                push!(records[file][label], [
                    seed,
                    cond_paper, pr_paper, rc_paper, f1_paper, length(cluster_paper),
                    cond_floor, pr_floor, rc_floor, f1_floor, length(cluster_floor),
                ])
            end
            start_id += ntrials
        end
    end
    return records
end
 
ntrials = 50
datasets = ["data/UCLA26.mat","data/Brown11.mat","data/Duke14.mat","data/UPenn7.mat",
            "data/Yale4.mat","data/Stanford3.mat","data/MIT8.mat","data/Cornell5.mat"]
 
records_rounding_compare = eval_slq_facebook_rounding_compare(
    datasets, ntrials, delta=0.0, q=1.2, eval_labels=[2008.0,2009.0], min_size=100)
save("results/records-slq-rounding-compare.jld2", records_rounding_compare)
 
# Each row: [seed, cond_paper, pr_paper, rc_paper, f1_paper, size_paper,
#                  cond_floor, pr_floor, rc_floor, f1_floor, size_floor]
 
println("\n" * "="^100)
@printf("%-22s %8s | %8s %8s %8s | %8s %8s %8s\n",
        "file / label", "n", "size_pp", "f1_pp", "cond_pp", "size_fl", "f1_fl", "cond_fl")
println("="^100)
 
all_size_paper = Float64[]; all_size_floor = Float64[]
all_f1_paper   = Float64[]; all_f1_floor   = Float64[]
 
for (file, by_label) in records_rounding_compare
    for (label, rows) in by_label
        rows = reduce(hcat, rows)'
 
        size_paper = rows[:,6];  f1_paper = rows[:,5];  cond_paper = rows[:,2]
        size_floor = rows[:,11]; f1_floor = rows[:,10]; cond_floor = rows[:,7]
 
        append!(all_size_paper, size_paper); append!(all_size_floor, size_floor)
        append!(all_f1_paper,   f1_paper);    append!(all_f1_floor,   f1_floor)
 
        @printf("%-22s %8d | %8.1f %8.3f %8.3f | %8.1f %8.3f %8.3f\n",
                "$(basename(file))/$label", size(rows,1),
                mean(size_paper), mean(f1_paper), mean(cond_paper),
                mean(size_floor), mean(f1_floor), mean(cond_floor))
    end
end
 
println("="^100)
@printf("%-22s %8s | %8.1f %8.3f %8s | %8.1f %8.3f %8s\n",
        "OVERALL", "", mean(all_size_paper), mean(all_f1_paper), "",
        mean(all_size_floor), mean(all_f1_floor), "")
println("="^100)
 
n_paper_under_100 = count(<(100), all_size_paper)
@printf("\nFraction of trials where the unrestricted rounding naturally\n")
@printf("returns FEWER than 100 nodes: %.1f%% (%d / %d)\n",
        100*n_paper_under_100/length(all_size_paper), n_paper_under_100, length(all_size_paper))
 
@printf("\nMean F1, unrestricted rounding : %.4f\n", mean(all_f1_paper))
@printf("Mean F1, min_size=100 floor    : %.4f\n", mean(all_f1_floor))
@printf("Difference (unrestricted - floor): %.4f\n", mean(all_f1_paper) - mean(all_f1_floor))