"""
    run_comparison_ablation_slq.jl (FD, CLF, SLQ-Unweighted, SLQ-Weighted)

    Reported methods:
      FD           : label-free ell_2 flow diffusion, single seed, no hyperparameters.
      CLF          : classifier-only cluster (hard threshold at 0.5), no hyperparameters.
      SLQ-Unw      : strongly local p-norm-cut diffusion (Liu & Gleich, 2020), run on the UNWEIGHTED graph
      SLQ-Weighted : same SLQ solver, run on a probability-prior weighted graph derived from a locally-trained classifier (w_hat_uv = eps + (1-eps)*p_u*p_v).
"""

include("../WFD/WFD.jl")
include("../WFD/common.jl")
include("../SLQ/SLQ.jl")
include("../src/l1_methods.jl")
include("../src/edge_weight_builders.jl")
include("common_setup.jl")

using Random
using LinearAlgebra
using HDF5
using SparseArrays

using ScikitLearn
@sk_import linear_model: LogisticRegression



parsed_args = parse_commandline_args()
dataset    = get(parsed_args, "dataset", "")

num_trials = get(parsed_args, "num_trials", 100)
num_seeds  = get(parsed_args, "num_seeds", 100)
num_pseudo = get(parsed_args, "num_pseudo", 100)
seed_rng   = get(parsed_args, "seed", 0)
target_start = get(parsed_args, "target_start", 1)
target_end   = get(parsed_args, "target_end", 0)

lambda_prob = .0
slq_max_iters  = 100000 
output = get(parsed_args, "output", "") *
         "_trials_$(num_trials)_seeds_$(num_seeds)_pseudo_$(num_pseudo)_lambda_$(lambda_prob)_seed_rng_$(seed_rng)_slq_unw_w_$(target_start)-$(target_end)_iters_tracked_$(slq_max_iters).h5"

Random.seed!(seed_rng)
@printf("RNG seed: %d\n", seed_rng)

G, ll, X, labels_gt, n, num_classes = load_dataset(dataset)

Z = zeros(n, 1)
edge_weight_z = edge_weights(G, Z, 0.0)   # unweighted graph

min_output_size = 100
sink_degree = [Float64(d) for d in G.degree]

# Precompute the unweighted SLQ graph ONCE
G_slq_unweighted = adjlist_weights_to_slq_graph(G, edge_weight_z)


const SLQ_PROB_EPS = 0.01


slq_q_vals     = [1.2, 1.4, 1.6, 2.0, 4.0, 8.0]
slq_gamma_vals = [0.05, 0.1]
slq_kappa_vals = [0.002, 0.005, 0.01]
slq_rho        = 0.5               # fixed everywhere in the paper
slq_delta      = 0.0               # delta=0 -> pure q-norm loss, no q-Huber smoothing
slq_eps        = 1.0e-8            # paper's epsilon (SLQ's internal binary-search tolerance); passed explicitly 

n_slq_q      = length(slq_q_vals)
n_slq_gamma  = length(slq_gamma_vals)
n_slq_kappa  = length(slq_kappa_vals)
n_slq_combos = n_slq_q * n_slq_gamma * n_slq_kappa

@printf("SLQ grid: q=%s gamma=%s kappa=%s max_iters=%d (%d combinations, used for both graph variants)\n",
        string(slq_q_vals), string(slq_gamma_vals), string(slq_kappa_vals), slq_max_iters, n_slq_combos)

target_end_resolved = target_end > 0 ? min(target_end, num_classes) : num_classes
targets = collect(target_start:target_end_resolved)
nt = length(targets)

# Result storage [classes x trials], kept methods only

method_keys = ["FD", "CLF", "SLQ-Unw", "SLQ-Weighted"]

F1_FD_single   = zeros(nt, num_trials)
F1_CLF         = zeros(nt, num_trials)
F1_SLQ_unw     = zeros(nt, num_trials)   # best over (q, gamma, kappa), unweighted graph
F1_SLQ_w       = zeros(nt, num_trials)   # best over (q, gamma, kappa), weighted graph

F1_SLQ_unw_all = zeros(nt, num_trials, n_slq_q, n_slq_gamma, n_slq_kappa)
F1_SLQ_w_all   = zeros(nt, num_trials, n_slq_q, n_slq_gamma, n_slq_kappa)

RT_FD_single = zeros(nt, num_trials)
RT_CLF       = zeros(nt, num_trials)
RT_SLQ_unw   = zeros(nt, num_trials)   # averaged over the (q,gamma,kappa) grid
RT_SLQ_w     = zeros(nt, num_trials)

RT_CLF_train           = zeros(nt, num_trials)
RT_CLF_predict_proba   = zeros(nt, num_trials)
RT_CLF_predict_cluster = zeros(nt, num_trials)
RT_CLF_train_proba     = zeros(nt, num_trials)
RT_CLF_train_cluster   = zeros(nt, num_trials)

RT_SLQ_unw_all = fill(NaN, nt, num_trials, n_slq_q, n_slq_gamma, n_slq_kappa)
RT_SLQ_w_all   = fill(NaN, nt, num_trials, n_slq_q, n_slq_gamma, n_slq_kappa)

# Per-(class,trial,q,gamma,kappa) iteration counts returned by SLQ.slq_diffusion
Iters_SLQ_unw_all = fill(NaN, nt, num_trials, n_slq_q, n_slq_gamma, n_slq_kappa)
Iters_SLQ_w_all   = fill(NaN, nt, num_trials, n_slq_q, n_slq_gamma, n_slq_kappa)

RTW_ourprob  = zeros(nt, num_trials)   # time to build probability-prior weights
RTW_slqgraph = zeros(nt, num_trials)   # time to build SLQ's WEIGHTED sparse graph (unweighted graph is built once, outside the loop)

VALID = falses(nt, num_trials)
RT_FD_source      = zeros(nt, num_trials)
RT_PRE_fdnorm     = zeros(nt, num_trials)
RT_PRE_seedselect = zeros(nt, num_trials)
RT_PRE_multiseed  = zeros(nt, num_trials)
RT_PRE_yprobmix   = zeros(nt, num_trials)

HP_SLQ_unw_q     = zeros(nt, num_trials)
HP_SLQ_unw_gamma = zeros(nt, num_trials)
HP_SLQ_unw_kappa = zeros(nt, num_trials)
HP_SLQ_w_q       = zeros(nt, num_trials)
HP_SLQ_w_gamma   = zeros(nt, num_trials)
HP_SLQ_w_kappa   = zeros(nt, num_trials)

# Iteration count AT the best-F1 hyperparameter combination, per method variant, a quick single-number check of "was the reported best-F1 run
# converged" without needing to dig through the full _all array every time.
HP_SLQ_unw_iters = fill(NaN, nt, num_trials)
HP_SLQ_w_iters   = fill(NaN, nt, num_trials)

for (ci, c) in enumerate(targets)

    K, k, vol_K, seed_pool, actual_trials = class_seed_pool(G, ll, labels_gt, c, num_trials)

    y_binary = zeros(n)
    y_binary[K] .= 1.0

    for j in 1:actual_trials
        seed = seed_pool[j]

        #  FD baseline 
        tw0 = time()
        source_init = zeros(n)
        source_init[seed] = 10.0 * vol_K
        RT_FD_source[ci, j] = time() - tw0

        t0 = time()
        x_init = WFD(G, source_init, sink_degree,
                     weights=edge_weight_z, max_iters=100, epsilon=1.0e-4, rng = seed_rng)
        C_init, _ = sweepcut(G, x_init, edge_weight_z, min_size=min_output_size)
        RT_FD_single[ci, j] = time() - t0
        F1_FD_single[ci, j] = compute_f1(C_init, K)

        tw0 = time()
        max_x_init = maximum(x_init)
        y_prob_FD = x_init ./ max_x_init
        x_FD = y_prob_FD
        RT_PRE_fdnorm[ci, j] = time() - tw0

        tw0 = time()
        k_pseudo = min(num_pseudo, length(x_init))
        pos_ids = partialsortperm(x_init, 1:k_pseudo, rev=true)
        neg_ids = partialsortperm(x_init, 1:k_pseudo)

        train_ids = vcat(pos_ids, neg_ids)
        X_train   = X[train_ids, :]
        y_train   = y_binary[train_ids]
        RT_PRE_seedselect[ci, j] = time() - tw0

        if length(unique(y_train)) < 2
            @printf("  Trial %d: degenerate pseudo-labels, skipping\n", j)
            continue
        end
        VALID[ci, j] = true

        clf = LogisticRegression(C=1.0, tol=1e-6, class_weight="balanced",
                                 max_iter=1000, solver="lbfgs")

        t0 = time()
        clf.fit(X_train, y_train)
        RT_CLF_train[ci, j] = time() - t0

        t0 = time()
        y_prob_LR = clf.predict_proba(X)[:, 2]
        RT_CLF_predict_proba[ci, j] = time() - t0

        t0 = time()
        y_pred = Int64.(y_prob_LR .>= 0.5)
        C_clf = findall(x -> x == 1, y_pred)
        RT_CLF_predict_cluster[ci, j] = time() - t0

        RT_CLF_train_proba[ci, j] = RT_CLF_train[ci, j] + RT_CLF_predict_proba[ci, j]
        RT_CLF_train_cluster[ci, j] = RT_CLF_train_proba[ci, j] + RT_CLF_predict_cluster[ci, j]
        RT_CLF[ci, j] = RT_CLF_train_cluster[ci, j]

        F1_CLF[ci, j] = compute_f1(C_clf, K)

        tw0 = time()
        multi_seeds = copy(pos_ids)[1:num_seeds]
        RT_PRE_multiseed[ci, j] = time() - tw0

        tw0 = time()
        y_prob = lambda_prob .* y_prob_FD .+ (1 - lambda_prob) .* y_prob_LR
        RT_PRE_yprobmix[ci, j] = time() - tw0

        # SLQ-Weighted graph: probability-prior weights
        tw0 = time()
        prob_weights = lfd_our_prob_weights(G, y_prob, SLQ_PROB_EPS)
        RTW_ourprob[ci, j] = time() - tw0

        tw0 = time()
        G_slq_weighted = adjlist_weights_to_slq_graph(G, prob_weights)
        RTW_slqgraph[ci, j] = time() - tw0

        # SLQ-Unw: q x gamma x kappa sweep on the UNWEIGHTED graph
        best_unw_f1 = 0.0
        best_unw_q = 0.0; best_unw_gamma = 0.0; best_unw_kappa = 0.0
        best_unw_iters = NaN
        rt_unw_sum = 0.0

        for (qi, q_slq) in enumerate(slq_q_vals)
            for (gi, gamma_slq) in enumerate(slq_gamma_vals)
                for (ki, kappa_slq) in enumerate(slq_kappa_vals)
                    t0 = time()
                    x_slq, r_slq, iters_slq = SLQ.slq_diffusion(
                        G_slq_unweighted, multi_seeds, gamma_slq, kappa_slq, slq_rho,
                        SLQ.loss_type(q_slq, slq_delta);
                        epsilon = slq_eps,
                        max_iters = slq_max_iters,
                        progress = false)
                    C_slq, _ = sweepcut(G, x_slq, edge_weight_z, min_size=min_output_size)
                    dt = time() - t0
                    rt_unw_sum += dt

                    RT_SLQ_unw_all[ci, j, qi, gi, ki]    = dt
                    Iters_SLQ_unw_all[ci, j, qi, gi, ki] = iters_slq
                    f1_slq = compute_f1(C_slq, K)
                    F1_SLQ_unw_all[ci, j, qi, gi, ki] = f1_slq

                    if f1_slq > best_unw_f1
                        best_unw_f1 = f1_slq
                        best_unw_q = q_slq; best_unw_gamma = gamma_slq; best_unw_kappa = kappa_slq
                        best_unw_iters = iters_slq
                    end
                end
            end
        end

        F1_SLQ_unw[ci, j]        = best_unw_f1
        RT_SLQ_unw[ci, j]        = rt_unw_sum / n_slq_combos
        HP_SLQ_unw_q[ci, j]      = best_unw_q
        HP_SLQ_unw_gamma[ci, j]  = best_unw_gamma
        HP_SLQ_unw_kappa[ci, j]  = best_unw_kappa
        HP_SLQ_unw_iters[ci, j]  = best_unw_iters

        # SLQ-Weighted: q x gamma x kappa sweep on the probability-weighted graph 
        best_w_f1 = 0.0
        best_w_q = 0.0; best_w_gamma = 0.0; best_w_kappa = 0.0
        best_w_iters = NaN
        rt_w_sum = 0.0

        for (qi, q_slq) in enumerate(slq_q_vals)
            for (gi, gamma_slq) in enumerate(slq_gamma_vals)
                for (ki, kappa_slq) in enumerate(slq_kappa_vals)
                    t0 = time()
                    x_slq, r_slq, iters_slq = SLQ.slq_diffusion(
                        G_slq_weighted, multi_seeds, gamma_slq, kappa_slq, slq_rho,
                        SLQ.loss_type(q_slq, slq_delta);
                        epsilon = slq_eps,
                        max_iters = slq_max_iters,
                        progress = false)
                    C_slq, _ = sweepcut(G, x_slq, edge_weight_z, min_size=min_output_size)
                    dt = time() - t0
                    rt_w_sum += dt

                    RT_SLQ_w_all[ci, j, qi, gi, ki]    = dt
                    Iters_SLQ_w_all[ci, j, qi, gi, ki] = iters_slq
                    f1_slq = compute_f1(C_slq, K)
                    F1_SLQ_w_all[ci, j, qi, gi, ki] = f1_slq

                    if f1_slq > best_w_f1
                        best_w_f1 = f1_slq
                        best_w_q = q_slq; best_w_gamma = gamma_slq; best_w_kappa = kappa_slq
                        best_w_iters = iters_slq
                    end
                end
            end
        end

        F1_SLQ_w[ci, j]        = best_w_f1
        RT_SLQ_w[ci, j]        = rt_w_sum / n_slq_combos
        HP_SLQ_w_q[ci, j]      = best_w_q
        HP_SLQ_w_gamma[ci, j]  = best_w_gamma
        HP_SLQ_w_kappa[ci, j]  = best_w_kappa
        HP_SLQ_w_iters[ci, j]  = best_w_iters

        n_unw_capped = count(x -> !isnan(x) && x >= slq_max_iters, @view Iters_SLQ_unw_all[ci, j, :, :, :])
        n_w_capped   = count(x -> !isnan(x) && x >= slq_max_iters, @view Iters_SLQ_w_all[ci, j, :, :, :])

        @printf("  t%02d FD=%5.3f CLF=%5.3f | SLQ-Unw=%5.3f (q=%.1f g=%.2f k=%.3f iters=%d/%d capped=%d/%d) | SLQ-W=%5.3f (q=%.1f g=%.2f k=%.3f iters=%d/%d capped=%d/%d)\n",
        j,
        100*F1_FD_single[ci,j], 100*F1_CLF[ci,j],
        100*best_unw_f1, best_unw_q, best_unw_gamma, best_unw_kappa, Int(best_unw_iters), slq_max_iters, n_unw_capped, n_slq_combos,
        100*best_w_f1, best_w_q, best_w_gamma, best_w_kappa, Int(best_w_iters), slq_max_iters, n_w_capped, n_slq_combos)
        @printf("  RT(s) FD=%6.4f CLF=%6.4f | SLQ-Unw=%6.4f | SLQ-W=%6.4f\n",
        RT_FD_single[ci,j], RT_CLF[ci,j], RT_SLQ_unw[ci,j], RT_SLQ_w[ci,j])
    end
end

method_mat = Dict(
    "FD"           => F1_FD_single,
    "CLF"          => F1_CLF,
    "SLQ-Unw"      => F1_SLQ_unw,
    "SLQ-Weighted" => F1_SLQ_w,
)
rt_mat = Dict(
    "FD"           => RT_FD_single,
    "CLF"          => RT_CLF,
    "SLQ-Unw"      => RT_SLQ_unw,
    "SLQ-Weighted" => RT_SLQ_w,
)

class_ids_kept, class_means, class_medians, class_rt_means =
    compute_class_summaries(method_keys, method_mat, rt_mat, targets, VALID, num_trials)

# Per-class fraction of (trial,q,gamma,kappa) cells that hit max_iters, for each SLQ variant
class_unw_capped_frac = Float64[]
class_w_capped_frac   = Float64[]

for (ci, c) in enumerate(targets)
    active = findall(j -> VALID[ci, j], 1:num_trials)
    if isempty(active); continue; end

    unw_slice = @view Iters_SLQ_unw_all[ci, active, :, :, :]
    w_slice   = @view Iters_SLQ_w_all[ci, active, :, :, :]
    n_unw_total = count(!isnan, unw_slice)
    n_w_total   = count(!isnan, w_slice)
    n_unw_cap   = count(x -> !isnan(x) && x >= slq_max_iters, unw_slice)
    n_w_cap     = count(x -> !isnan(x) && x >= slq_max_iters, w_slice)
    push!(class_unw_capped_frac, n_unw_total > 0 ? n_unw_cap / n_unw_total : NaN)
    push!(class_w_capped_frac,   n_w_total   > 0 ? n_w_cap   / n_w_total   : NaN)
end

print_summary_tables(method_keys, class_ids_kept, class_means, class_medians, class_rt_means;
                      width=13,
                      runtime_caption="(excludes all RTW_* weight / graph-build time and other preprocessing)")


iheader = "Class | SLQ-Unw cap% SLQ-Weighted cap%"
isep    = "-"^length(iheader)
@printf("\n%s\n", isep)
@printf("FRACTION OF (trial,q,gamma,kappa) CELLS THAT HIT max_iters=%d (convergence health)\n", slq_max_iters)
@printf("%s\n%s\n", iheader, isep)
for (i, c) in enumerate(class_ids_kept)
    @printf("%5d | %12.2f %17.2f\n", c, 100*class_unw_capped_frac[i], 100*class_w_capped_frac[i])
end
@printf("%s\n", isep)
@printf("%5s | %12.2f %17.2f\n", "AVG",
        100*mean(filter(!isnan, class_unw_capped_frac)),
        100*mean(filter(!isnan, class_w_capped_frac)))

if !isempty(output)
    out_dir = dirname(output)
    if !isempty(out_dir) && !isdir(out_dir)
        mkpath(out_dir)
    end

    h5open(output, "w") do h5file
        create_group(h5file, "results")

        write(h5file, "results/F1_FD_single",   F1_FD_single)
        write(h5file, "results/F1_CLF",         F1_CLF)
        write(h5file, "results/F1_SLQ_unw",     F1_SLQ_unw)
        write(h5file, "results/F1_SLQ_w",       F1_SLQ_w)
        write(h5file, "results/F1_SLQ_unw_all", F1_SLQ_unw_all)
        write(h5file, "results/F1_SLQ_w_all",   F1_SLQ_w_all)

        write(h5file, "results/slq_prob_eps",   SLQ_PROB_EPS)
        write(h5file, "results/slq_q_vals",     slq_q_vals)
        write(h5file, "results/slq_gamma_vals", slq_gamma_vals)
        write(h5file, "results/slq_kappa_vals", slq_kappa_vals)
        write(h5file, "results/slq_rho",   slq_rho)
        write(h5file, "results/slq_delta", slq_delta)
        write(h5file, "results/slq_eps",   slq_eps)
        write(h5file, "results/slq_max_iters", slq_max_iters)

        write(h5file, "results/RT_FD_single",           RT_FD_single)
        write(h5file, "results/RT_CLF",                 RT_CLF)
        write(h5file, "results/RT_CLF_train",           RT_CLF_train)
        write(h5file, "results/RT_CLF_predict_proba",   RT_CLF_predict_proba)
        write(h5file, "results/RT_CLF_predict_cluster", RT_CLF_predict_cluster)
        write(h5file, "results/RT_CLF_train_proba",     RT_CLF_train_proba)
        write(h5file, "results/RT_CLF_train_cluster",   RT_CLF_train_cluster)
        write(h5file, "results/RT_SLQ_unw",     RT_SLQ_unw)
        write(h5file, "results/RT_SLQ_w",       RT_SLQ_w)
        write(h5file, "results/RT_SLQ_unw_all", RT_SLQ_unw_all)
        write(h5file, "results/RT_SLQ_w_all",   RT_SLQ_w_all)

        # iteration-count arrays (per hp combo, and at the best-F1 combo)
        write(h5file, "results/Iters_SLQ_unw_all", Iters_SLQ_unw_all)
        write(h5file, "results/Iters_SLQ_w_all",   Iters_SLQ_w_all)
        write(h5file, "results/HP_SLQ_unw_iters",  HP_SLQ_unw_iters)
        write(h5file, "results/HP_SLQ_w_iters",    HP_SLQ_w_iters)

        write(h5file, "results/RTW_ourprob",  RTW_ourprob)
        write(h5file, "results/RTW_slqgraph", RTW_slqgraph)

        write(h5file, "results/RT_FD_source",      RT_FD_source)
        write(h5file, "results/RT_PRE_fdnorm",     RT_PRE_fdnorm)
        write(h5file, "results/RT_PRE_seedselect", RT_PRE_seedselect)
        write(h5file, "results/RT_PRE_multiseed",  RT_PRE_multiseed)
        write(h5file, "results/RT_PRE_yprobmix",   RT_PRE_yprobmix)

        for kkey in method_keys
            safe_key = replace(kkey, "-" => "_")
            write(h5file, "results/RT_METHOD_ONLY_" * safe_key, rt_mat[kkey])
        end

        write(h5file, "results/HP_SLQ_unw_q",     HP_SLQ_unw_q)
        write(h5file, "results/HP_SLQ_unw_gamma", HP_SLQ_unw_gamma)
        write(h5file, "results/HP_SLQ_unw_kappa", HP_SLQ_unw_kappa)
        write(h5file, "results/HP_SLQ_w_q",       HP_SLQ_w_q)
        write(h5file, "results/HP_SLQ_w_gamma",   HP_SLQ_w_gamma)
        write(h5file, "results/HP_SLQ_w_kappa",   HP_SLQ_w_kappa)

        write(h5file, "results/seed_rng", seed_rng)
    end
    @printf("\nSaved -> %s\n", output)
end
