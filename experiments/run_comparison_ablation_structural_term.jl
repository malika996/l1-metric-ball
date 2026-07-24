"""
    run_comparison_ablation_structural_term.jl

Ablation study: effect of the structural term

Reported methods:
  FD          : label-free ℓ2 flow diffusion reference, single seed, no HPs.
  CLF         : classifier-only reference, thresholded at probability 0.5.
  LFDp_Unw    : \ell_2 WFD, multi-seed, run on the unweighted graph. Tuned over theta_mult only. Matches "\ell_2-Uni".
  LFDp_Geom   : \ell_2 WFD, multi-seed, using the raw structural score w_uv = min(x_FD[u], x_FD[v]) directly as the edge weight.
               Matches "\ell_2-Struct".
  L1_Unw_Dyn  : \ell_1 metric-ball diffusion (dynamic stopping), using edge_weight_z directly as cost. Hyperparameter-free. Matches "MB-Uni"
  L1_Geom_Dyn : \ell_1 metric-ball diffusion (dynamic stopping), using only the structural factor c_uv = (mu + J(u,v))^(-alpha) as cost.
                Matches "MB-Uni-Struct".

"""

include("../WFD/WFD.jl")
include("../WFD/common.jl")
include("../src/l1_methods.jl")
include("../src/edge_weight_builders.jl")
include("common_setup.jl")
using Random
using LinearAlgebra
using HDF5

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

output = get(parsed_args, "output", "") *
         "_trials_$(num_trials)_seeds_$(num_seeds)_pseudo_$(num_pseudo)_lambda_$(lambda_prob)_seed_rng_$(seed_rng)_trimmed_$(target_start)-$(target_end)_structural_ablation.h5"

Random.seed!(seed_rng)
@printf("RNG seed: %d\n", seed_rng)

G, ll, X, labels_gt, n, num_classes = load_dataset(dataset)

Z = zeros(n, 1)
edge_weight_z = edge_weights(G, Z, 0.0)

min_output_size = 100
sink_degree = [Float64(d) for d in G.degree]

lfd_theta_mults = [2.0, 3.0, 5.0]
l1_mu_vals      = [0.01]
l1_alpha_vals   = [4.0]

n_l1_mu    = length(l1_mu_vals)
n_l1_alpha = length(l1_alpha_vals)
n_l1_geom_combos = n_l1_mu * n_l1_alpha
n_l2_combos = length(lfd_theta_mults)

target_end_resolved = target_end > 0 ? min(target_end, num_classes) : num_classes
targets = collect(target_start:target_end_resolved)
nt = length(targets)


F1_FD_single      = zeros(nt, num_trials)
F1_CLF            = zeros(nt, num_trials)
F1_LFDp_Unw       = zeros(nt, num_trials)
F1_LFDp_Geom      = zeros(nt, num_trials)
F1_L1_Unw_Dyn     = zeros(nt, num_trials)
F1_L1_Geom_Dyn    = zeros(nt, num_trials)

F1_LFDp_Unw_all    = fill(NaN, nt, num_trials, length(lfd_theta_mults))
F1_LFDp_Geom_all   = fill(NaN, nt, num_trials, length(lfd_theta_mults))
F1_L1_Geom_Dyn_all = fill(NaN, nt, num_trials, n_l1_mu, n_l1_alpha)

RT_FD_single = zeros(nt, num_trials)
RT_CLF       = zeros(nt, num_trials)

RT_CLF_train           = zeros(nt, num_trials)
RT_CLF_predict_proba   = zeros(nt, num_trials)
RT_CLF_predict_cluster = zeros(nt, num_trials)
RT_CLF_train_proba     = zeros(nt, num_trials)
RT_CLF_train_cluster   = zeros(nt, num_trials)

RT_LFDp_Unw    = zeros(nt, num_trials)
RT_LFDp_Geom   = zeros(nt, num_trials)
RT_L1_Unw_Dyn  = zeros(nt, num_trials)
RT_L1_Geom_Dyn = zeros(nt, num_trials)

RT_LFDp_Unw_all    = fill(NaN, nt, num_trials, length(lfd_theta_mults))
RT_LFDp_Geom_all   = fill(NaN, nt, num_trials, length(lfd_theta_mults))
RT_L1_Geom_Dyn_all = fill(NaN, nt, num_trials, n_l1_mu, n_l1_alpha)

RTW_wij       = zeros(nt, num_trials)
RTW_l1jacfac_ma = fill(NaN, nt, num_trials, n_l1_mu, n_l1_alpha)

VALID = falses(nt, num_trials)
RT_FD_source      = zeros(nt, num_trials)
RT_PRE_fdnorm     = zeros(nt, num_trials)
RT_PRE_seedselect = zeros(nt, num_trials)
RT_PRE_multiseed  = zeros(nt, num_trials)

RTW_sources_theta = fill(NaN, nt, num_trials, length(lfd_theta_mults))
RTW_sources     = zeros(nt, num_trials)
RTW_l1jacfac    = zeros(nt, num_trials)

HP_LFDp_Unw_theta  = zeros(nt, num_trials)
HP_LFDp_Geom_theta = zeros(nt, num_trials)
HP_L1_Geom_Dyn_mu    = zeros(nt, num_trials)
HP_L1_Geom_Dyn_alpha = zeros(nt, num_trials)

for (ci, c) in enumerate(targets)

    K, k, vol_K, seed_pool, actual_trials = class_seed_pool(G, ll, labels_gt, c, num_trials)

    y_binary = zeros(n)
    y_binary[K] .= 1.0

    for j in 1:actual_trials
        seed = seed_pool[j]

        # FD baseline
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

        # Pseudo-labels, needed only to train CLF (reference-only)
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
        vol_seeds   = sum(G.degree[multi_seeds])
        RT_PRE_multiseed[ci, j] = time() - tw0

        # Precomputes shared across the ablation methods
        tw0 = time()
        wij_weights = weights_instead_of_jaccard(G, x_FD)
        RTW_wij[ci, j] = time() - tw0

        sources_by_theta = Vector{Vector{Float64}}(undef, length(lfd_theta_mults))
        rtw_sources = 0.0
        for (ti, theta_mult) in enumerate(lfd_theta_mults)
            tw0 = time()
            s = zeros(n)
            if vol_seeds > 0
                s[multi_seeds] = theta_mult * vol_K / vol_seeds .* G.degree[multi_seeds]
            else
                s[seed] = theta_mult * vol_K
            end
            sources_by_theta[ti] = s
            dt = time() - tw0
            RTW_sources_theta[ci, j, ti] = dt
            rtw_sources += dt
        end
        RTW_sources[ci, j] = rtw_sources

        # LFDp_Unw: theta sweep, unweighted graph
        best_lu_f1 = 0.0; best_lu_th = 0.0
        rt_lu_sum = 0.0

        for (ti, theta_mult) in enumerate(lfd_theta_mults)
            source_lfd = sources_by_theta[ti]

            t0 = time()
            x_run = WFD(G, copy(source_lfd), sink_degree,
                        weights=edge_weight_z, max_iters=100, epsilon=1.0e-4, rng = seed_rng)
            C_run, _ = sweepcut(G, x_run, edge_weight_z, min_size=min_output_size)
            dt = time() - t0; rt_lu_sum += dt
            RT_LFDp_Unw_all[ci, j, ti] = dt
            f1 = compute_f1(C_run, K)
            F1_LFDp_Unw_all[ci, j, ti] = f1
            if f1 > best_lu_f1
                best_lu_f1 = f1; best_lu_th = theta_mult
            end
        end

        F1_LFDp_Unw[ci, j]  = best_lu_f1
        RT_LFDp_Unw[ci, j]  = rt_lu_sum / n_l2_combos
        HP_LFDp_Unw_theta[ci, j]  = best_lu_th

        # LFDp_Geom: theta sweep, weights = wij_weights directly
        best_lg_f1 = 0.0; best_lg_th = 0.0
        rt_lg_sum = 0.0

        for (ti, theta_mult) in enumerate(lfd_theta_mults)
            source_lfd = sources_by_theta[ti]

            t0 = time()
            x_run = WFD(G, copy(source_lfd), sink_degree,
                        weights=wij_weights, max_iters=100, epsilon=1.0e-4, rng = seed_rng)
            C_run, _ = sweepcut(G, x_run, edge_weight_z, min_size=min_output_size)
            dt = time() - t0; rt_lg_sum += dt
            RT_LFDp_Geom_all[ci, j, ti] = dt
            f1 = compute_f1(C_run, K)
            F1_LFDp_Geom_all[ci, j, ti] = f1
            if f1 > best_lg_f1
                best_lg_f1 = f1; best_lg_th = theta_mult
            end
        end

        F1_LFDp_Geom[ci, j]  = best_lg_f1
        RT_LFDp_Geom[ci, j]  = rt_lg_sum / n_l2_combos
        HP_LFDp_Geom_theta[ci, j]  = best_lg_th

        # L1_Unw_Dyn: hyperparameter-free, reuses edge_weight_z directly
        t0 = time()
        C_unw_dyn = l1_metric_clustering_dynamic(G, multi_seeds, edge_weight_z, k)
        RT_L1_Unw_Dyn[ci, j] = time() - t0
        F1_L1_Unw_Dyn[ci, j] = compute_f1(C_unw_dyn, K)

        # L1_Geom_Dyn: structural-only cost, mu x alpha sweep
        best_lgd_f1 = 0.0; bst_lgd_m = 0.0; bst_lgd_a = 0.0
        rt_lgd_sum = 0.0
        rtw_l1jacfac_sum = 0.0

        for (mi, mu_l1) in enumerate(l1_mu_vals)
            for (ai, alpha_l1) in enumerate(l1_alpha_vals)
                tw0 = time()
                structural_costs = jaccard_only_costs(G, wij_weights, alpha_l1, mu_l1)
                dt = time() - tw0
                RTW_l1jacfac_ma[ci, j, mi, ai] = dt
                rtw_l1jacfac_sum += dt

                t0 = time()
                C_lgd = l1_metric_clustering_dynamic(G, multi_seeds, structural_costs, k)
                dt = time() - t0; rt_lgd_sum += dt
                RT_L1_Geom_Dyn_all[ci, j, mi, ai] = dt
                f1_lgd = compute_f1(C_lgd, K)
                F1_L1_Geom_Dyn_all[ci, j, mi, ai] = f1_lgd
                if f1_lgd > best_lgd_f1
                    best_lgd_f1 = f1_lgd
                    bst_lgd_m = mu_l1; bst_lgd_a = alpha_l1
                end
            end
        end
        RTW_l1jacfac[ci, j] = rtw_l1jacfac_sum

        F1_L1_Geom_Dyn[ci, j] = best_lgd_f1
        RT_L1_Geom_Dyn[ci, j] = rt_lgd_sum / n_l1_geom_combos
        HP_L1_Geom_Dyn_mu[ci, j]    = bst_lgd_m
        HP_L1_Geom_Dyn_alpha[ci, j] = bst_lgd_a

        @printf("  t%02d FD=%5.3f CLF=%5.3f | LFDp_Unw=%5.3f LFDp_Geom=%5.3f | L1_Unw_Dyn=%5.3f L1_Geom_Dyn=%5.3f\n",
        j,
        100*F1_FD_single[ci,j], 100*F1_CLF[ci,j],
        100*best_lu_f1, 100*best_lg_f1,
        100*F1_L1_Unw_Dyn[ci,j], 100*best_lgd_f1)
        @printf("  RT(s) FD=%6.4f CLF=%6.4f | LFDp_Unw=%6.4f LFDp_Geom=%6.4f | L1_Unw_Dyn=%6.4f L1_Geom_Dyn=%6.4f\n",
        RT_FD_single[ci,j], RT_CLF[ci,j],
        RT_LFDp_Unw[ci,j], RT_LFDp_Geom[ci,j],
        RT_L1_Unw_Dyn[ci,j], RT_L1_Geom_Dyn[ci,j])
    end
end

method_keys = ["FD", "CLF", "LFDp_Unw", "LFDp_Geom", "L1_Unw_Dyn", "L1_Geom_Dyn"]

method_mat = Dict(
    "FD"          => F1_FD_single,
    "CLF"         => F1_CLF,
    "LFDp_Unw"    => F1_LFDp_Unw,
    "LFDp_Geom"   => F1_LFDp_Geom,
    "L1_Unw_Dyn"  => F1_L1_Unw_Dyn,
    "L1_Geom_Dyn" => F1_L1_Geom_Dyn,
)
rt_mat = Dict(
    "FD"          => RT_FD_single,
    "CLF"         => RT_CLF,
    "LFDp_Unw"    => RT_LFDp_Unw,
    "LFDp_Geom"   => RT_LFDp_Geom,
    "L1_Unw_Dyn"  => RT_L1_Unw_Dyn,
    "L1_Geom_Dyn" => RT_L1_Geom_Dyn,
)

class_ids_kept, class_means, class_medians, class_rt_means =
    compute_class_summaries(method_keys, method_mat, rt_mat, targets, VALID, num_trials)

print_summary_tables(method_keys, class_ids_kept, class_means, class_medians, class_rt_means;
                      width=11,
                      runtime_caption="(excludes all RTW_* weight / transport-cost build time)")


if !isempty(output)
    out_dir = dirname(output)
    if !isempty(out_dir) && !isdir(out_dir)
        mkpath(out_dir)
    end

    h5open(output, "w") do h5file
        create_group(h5file, "results")

        write(h5file, "results/F1_FD_single",   F1_FD_single)
        write(h5file, "results/F1_CLF",         F1_CLF)
        write(h5file, "results/F1_LFDp_Unw",    F1_LFDp_Unw)
        write(h5file, "results/F1_LFDp_Geom",   F1_LFDp_Geom)
        write(h5file, "results/F1_L1_Unw_Dyn",  F1_L1_Unw_Dyn)
        write(h5file, "results/F1_L1_Geom_Dyn", F1_L1_Geom_Dyn)

        write(h5file, "results/F1_LFDp_Unw_all",    F1_LFDp_Unw_all)
        write(h5file, "results/F1_LFDp_Geom_all",   F1_LFDp_Geom_all)
        write(h5file, "results/F1_L1_Geom_Dyn_all", F1_L1_Geom_Dyn_all)

        write(h5file, "results/lfd_theta_mults", lfd_theta_mults)
        write(h5file, "results/l1_mu_vals",      l1_mu_vals)
        write(h5file, "results/l1_alpha_vals",   l1_alpha_vals)

        write(h5file, "results/RT_FD_single",           RT_FD_single)
        write(h5file, "results/RT_CLF",                 RT_CLF)
        write(h5file, "results/RT_CLF_train",           RT_CLF_train)
        write(h5file, "results/RT_CLF_predict_proba",   RT_CLF_predict_proba)
        write(h5file, "results/RT_CLF_predict_cluster", RT_CLF_predict_cluster)
        write(h5file, "results/RT_CLF_train_proba",     RT_CLF_train_proba)
        write(h5file, "results/RT_CLF_train_cluster",   RT_CLF_train_cluster)
        write(h5file, "results/RT_LFDp_Unw",    RT_LFDp_Unw)
        write(h5file, "results/RT_LFDp_Geom",   RT_LFDp_Geom)
        write(h5file, "results/RT_L1_Unw_Dyn",  RT_L1_Unw_Dyn)
        write(h5file, "results/RT_L1_Geom_Dyn", RT_L1_Geom_Dyn)

        write(h5file, "results/RT_LFDp_Unw_all",    RT_LFDp_Unw_all)
        write(h5file, "results/RT_LFDp_Geom_all",   RT_LFDp_Geom_all)
        write(h5file, "results/RT_L1_Geom_Dyn_all", RT_L1_Geom_Dyn_all)

        write(h5file, "results/RTW_wij",         RTW_wij)
        write(h5file, "results/RTW_l1jacfac_ma",  RTW_l1jacfac_ma)
        write(h5file, "results/RTW_l1jacfac",     RTW_l1jacfac)
        write(h5file, "results/RTW_sources_theta", RTW_sources_theta)
        write(h5file, "results/RTW_sources",       RTW_sources)

        write(h5file, "results/RT_FD_source",      RT_FD_source)
        write(h5file, "results/RT_PRE_fdnorm",     RT_PRE_fdnorm)
        write(h5file, "results/RT_PRE_seedselect", RT_PRE_seedselect)
        write(h5file, "results/RT_PRE_multiseed",  RT_PRE_multiseed)

        for kkey in method_keys
            write(h5file, "results/RT_METHOD_ONLY_" * kkey, rt_mat[kkey])
        end

        write(h5file, "results/HP_LFDp_Unw_theta",  HP_LFDp_Unw_theta)
        write(h5file, "results/HP_LFDp_Geom_theta", HP_LFDp_Geom_theta)
        write(h5file, "results/HP_L1_Geom_Dyn_mu",    HP_L1_Geom_Dyn_mu)
        write(h5file, "results/HP_L1_Geom_Dyn_alpha", HP_L1_Geom_Dyn_alpha)

        write(h5file, "results/VALID", UInt8.(VALID))
        write(h5file, "results/seed_rng", seed_rng)
    end
    @printf("\nSaved -> %s\n", output)
end