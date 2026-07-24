"""
    common_setup.jl

Shared setup and reporting utilities used by every run_comparison_*.jl
script. 
"""

using ArgParse
using Printf
using DelimitedFiles
using Statistics


function parse_commandline_args()
    s = ArgParseSettings()
    @add_arg_table! s begin
        "--dataset"
            help = "Path to dataset directory"
        "--output"
            help = "Path to output HDF5 file"
        "--num_trials"
            arg_type = Int
            default = 100
        "--num_pseudo"
            arg_type = Int
            default = 100
        "--seed"
            arg_type = Int
            default = 0
            help = "RNG seed for reproducibility"
        "--num_seeds"
            arg_type = Int
            default = 100
            help = "Number of seeds for experiments"
        "--target_start"
            arg_type = Int
            default = 1
            help = "First class index to process (1-based)"
        "--target_end"
            arg_type = Int
            default = 0
            help = "Last class index to process; 0 means \"through the last class\""
    end
    return parse_args(s)
end


# Loads labels/adj/attributes, builds G, restricts labels_gt to the
# largest connected component. Returns (G, ll, X, labels_gt, n, num_classes).
function load_dataset(dataset::String)
    labels_gt = vec(readdlm(dataset*"/labels.txt", ' ', Int64, '\n'))
    num_classes = length(unique(labels_gt))
    @printf("Classes: %d\n", num_classes)

    ll = Vector{Vector{Int64}}()
    for line in readlines(dataset*"/adj.txt")
        if isempty(strip(line))
            push!(ll, Int64[])
            continue
        end
        push!(ll, [parse(Int64, i) for i in split(strip(line), " ")])
    end
    degree_vec = [length(l) for l in ll]
    n = length(ll)
    @printf("Nodes: %d\n", n)

    G = AdjacencyList(ll, degree_vec, n)

    cc_all = connected_components(G)
    sizes_all = [length(c) for c in cc_all]
    largest_cc = argmax(sizes_all)
    @printf("Largest CC: %d nodes\n", length(cc_all[largest_cc]))
    for i in 1:length(cc_all)
        if i != largest_cc
            labels_gt[cc_all[i]] .= -1
        end
    end

    X = readdlm(dataset*"/attributes.txt", ' ', Float64, '\n')

    return G, ll, X, labels_gt, n, num_classes
end


# Builds the class-c seed pool from its largest connected subgraph.
# Returns (K, k, vol_K, seed_pool, actual_trials).
function class_seed_pool(G, ll, labels_gt, c, num_trials)
    K     = findall(x -> x == c, labels_gt)
    k     = length(K)
    vol_K = sum(G.degree[K])

    map_K = Dict(K[i] => i for i in 1:k)
    ll_sub = Vector{Vector{Int64}}()
    for id in K
        temp = Int64[]
        for nb in ll[id]
            if haskey(map_K, nb)
                push!(temp, map_K[nb])
            end
        end
        push!(ll_sub, temp)
    end
    deg_sub = [length(l) for l in ll_sub]
    G_sub = AdjacencyList(ll_sub, deg_sub, k)
    cc_sub = connected_components(G_sub)
    sizes_sub = [length(c_) for c_ in cc_sub]
    largest_sub = argmax(sizes_sub)
    seed_pool = [K[id] for id in cc_sub[largest_sub]]

    actual_trials = min(num_trials, length(seed_pool))

    @printf("\nClass %d  |K|=%d  vol(K)=%d  seed_pool=%d  trials=%d\n",
            c, k, vol_K, length(seed_pool), actual_trials)

    return K, k, vol_K, seed_pool, actual_trials
end


# Per-class mean/median F1 and mean runtime, over trials with VALID[ci,j]==true.
# Returns (class_ids_kept, class_means, class_medians, class_rt_means).
function compute_class_summaries(method_keys, method_mat, rt_mat, targets, VALID, num_trials)
    class_means    = Dict(k => Float64[] for k in method_keys)
    class_medians  = Dict(k => Float64[] for k in method_keys)
    class_rt_means = Dict(k => Float64[] for k in method_keys)
    class_ids_kept = Int64[]

    for (ci, c) in enumerate(targets)
        active = findall(j -> VALID[ci, j], 1:num_trials)
        if isempty(active); continue; end
        push!(class_ids_kept, c)
        for kkey in method_keys
            vals = method_mat[kkey][ci, active]
            push!(class_means[kkey],    mean(vals))
            push!(class_medians[kkey],  median(vals))
            push!(class_rt_means[kkey], mean(rt_mat[kkey][ci, active]))
        end
    end

    return class_ids_kept, class_means, class_medians, class_rt_means
end


# Prints the MEAN F1 / MEDIAN F1 / MEAN RUNTIME tables. width and
# runtime_caption vary by script (kept as params to preserve exact
# original per-script console output).
function print_summary_tables(method_keys, class_ids_kept, class_means, class_medians,
                               class_rt_means; width::Int=9, runtime_caption::String="")
    hdr_fmt = Printf.Format("%$(width)s")
    f3_fmt  = Printf.Format("%$(width).3f")
    f4_fmt  = Printf.Format("%$(width).4f")

    header = "Class | " * join([Printf.format(hdr_fmt, k) for k in method_keys], " ")
    sep    = "-"^length(header)

    @printf("\n%s\n", sep)
    @printf("MEAN F1 (over trials) per class\n")
    @printf("%s\n%s\n", header, sep)
    for (i, c) in enumerate(class_ids_kept)
        row = @sprintf("%5d | ", c) * join([Printf.format(f3_fmt, 100*class_means[k][i]) for k in method_keys], " ")
        @printf("%s\n", row)
    end
    @printf("%s\n", sep)
    avg_row = @sprintf("%5s | ", "AVG") * join([Printf.format(f3_fmt, 100*mean(class_means[k])) for k in method_keys], " ")
    @printf("%s\n\n", avg_row)

    @printf("%s\n", sep)
    @printf("MEDIAN F1 (over trials) per class\n")
    @printf("%s\n%s\n", header, sep)
    for (i, c) in enumerate(class_ids_kept)
        row = @sprintf("%5d | ", c) * join([Printf.format(f3_fmt, 100*class_medians[k][i]) for k in method_keys], " ")
        @printf("%s\n", row)
    end
    @printf("%s\n", sep)
    avg_row = @sprintf("%5s | ", "AVG") * join([Printf.format(f3_fmt, 100*mean(class_medians[k])) for k in method_keys], " ")
    @printf("%s\n\n", avg_row)

    @printf("%s\n", sep)
    @printf("MEAN METHOD-ONLY RUNTIME per hp combination (seconds) per class\n")
    if !isempty(runtime_caption)
        @printf("%s\n", runtime_caption)
    end
    @printf("%s\n%s\n", header, sep)
    for (i, c) in enumerate(class_ids_kept)
        row = @sprintf("%5d | ", c) * join([Printf.format(f4_fmt, class_rt_means[k][i]) for k in method_keys], " ")
        @printf("%s\n", row)
    end
    @printf("%s\n", sep)
    avg_row = @sprintf("%5s | ", "AVG") * join([Printf.format(f4_fmt, mean(class_rt_means[k])) for k in method_keys], " ")
    @printf("%s\n", avg_row)
end
