"""
    run_comparison_main.jl: FD, CLF, LFDp, LFDpP, L1Pg0Dyn, L1PgDyn 

    L1Pg0Dyn and L1PgDyn are the methods reported as "MB" and "MB-Struct" in the paper

    Overview:
      FD        : label-free ell_2 flow diffusion, single seed, no hyperparameters.
      CLF       : classifier-only cluster (hard threshold at 0.5), no hyperparameters.
      LFDp      : ell_2 WFD with "paper" (1-or-eps) hard-label weights (ell_2-Hard), eps fixed, theta tuned.
      LFDpP     : ell_2 WFD with probability-prior weights (ell_2-Prob), eps fixed, theta tuned.
      L1Pg0Dyn  : ell_1 metric-ball diffusion, probability-prior cost only (no structural factor), eps fixed, beta tuned, using l1_metric_clustering_dynamic. 
      This is the paper's "MB"
      L1PgDyn   : ell_1 metric-ball diffusion, probability-prior cost * structural (Jaccard-replacement) factor, eps/mu/alpha fixed, beta tuned, using l1_metric_clustering_dynamic.
                This is the paper's "MB-Struct"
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
         "_trials_$(num_trials)_seeds_$(num_seeds)_pseudo_$(num_pseudo)_lambda_$(lambda_prob)_seed_rng_$(seed_rng)_trimmed_$(target_start)-$(target_end)_main_dynonly.h5"

Random.seed!(seed_rng)
@printf("RNG seed: %d\n", seed_rng)

G, ll, X, labels_gt, n, num_classes = load_dataset(dataset)

Z = zeros(n, 1)
edge_weight_z = edge_weights(G, Z, 0.0)   # unweighted graph

min_output_size = 100
sink_degree = [Float64(d) for d in G.degree]

# Hyperparameter grids 
lfd_theta_mults = [2.0, 3.0, 5.0]
lfd_eps_vals    = [0.01]
l1_eps_vals     = [0.01]
l1_beta_vals    = [0.5, 2.0, 4.0]
l1_mu_vals      = [0.01]
l1_alpha_vals   = [4.0]  

n_l1_eps   = length(l1_eps_vals)
n_l1_beta  = length(l1_beta_vals)
n_l1_mu    = length(l1_mu_vals)
n_l1_alpha = length(l1_alpha_vals)

n_l2_combos = length(lfd_eps_vals) * length(lfd_theta_mults)   # eps x theta, for LFDp/LFDpP averaging

target_end_resolved = target_end > 0 ? min(target_end, num_classes) : num_classes
targets = collect(target_start:target_end_resolved)
nt = length(targets)


# Result storage [classes x trials], kept methods only

F1_FD_single      = zeros(nt, num_trials)
F1_CLF            = zeros(nt, num_trials)
F1_LFD_paper       = zeros(nt, num_trials)   # LFDp,  best over (eps,theta)
F1_LFD_paper_prob  = zeros(nt, num_trials)   # LFDpP, best over (eps,theta)
F1_L1_Pg0_Dyn      = zeros(nt, num_trials)   # L1Pg0Dyn, best over (eps,beta) -- "MB"
F1_L1_Pg_Dyn       = zeros(nt, num_trials)   # L1PgDyn,  best over (eps,beta,mu,alpha) -- "MB-Struct"

# Per-hyperparameter-combination F1 for EVERY tunable method (not FD/CLF)
F1_LFD_paper_all       = fill(NaN, nt, num_trials, length(lfd_eps_vals), length(lfd_theta_mults))
F1_LFD_paper_prob_all  = fill(NaN, nt, num_trials, length(lfd_eps_vals), length(lfd_theta_mults))
F1_L1_Pg0_Dyn_all      = zeros(nt, num_trials, n_l1_eps, n_l1_beta)
F1_L1_Pg_Dyn_all       = zeros(nt, num_trials, n_l1_eps, n_l1_beta, n_l1_mu, n_l1_alpha)

# Runtime storage [classes x trials], averaged over each method's grid
RT_FD_single = zeros(nt, num_trials)
RT_CLF       = zeros(nt, num_trials)

RT_CLF_train           = zeros(nt, num_trials)
RT_CLF_predict_proba   = zeros(nt, num_trials)
RT_CLF_predict_cluster = zeros(nt, num_trials)
RT_CLF_train_proba     = zeros(nt, num_trials)
RT_CLF_train_cluster   = zeros(nt, num_trials)

RT_LFD_paper       = zeros(nt, num_trials)
RT_LFD_paper_prob  = zeros(nt, num_trials)
RT_L1_Pg0_Dyn      = zeros(nt, num_trials)
RT_L1_Pg_Dyn       = zeros(nt, num_trials)

# Per-hyperparameter-combination runtime for EVERY tunable method
RT_LFDp_all   = fill(NaN, nt, num_trials, length(lfd_eps_vals), length(lfd_theta_mults))
RT_LFDpP_all  = fill(NaN, nt, num_trials, length(lfd_eps_vals), length(lfd_theta_mults))
RT_L1Pg0Dyn_all = fill(NaN, nt, num_trials, n_l1_eps, n_l1_beta)
RT_L1PgDyn_all  = fill(NaN, nt, num_trials, n_l1_eps, n_l1_beta, n_l1_mu, n_l1_alpha)

RTW_wij      = zeros(nt, num_trials)
RTW_paperw   = zeros(nt, num_trials)
RTW_lfdpp    = zeros(nt, num_trials)
RTW_ourprob  = zeros(nt, num_trials)
RTW_l1base   = zeros(nt, num_trials)
RTW_l1jacfac = zeros(nt, num_trials)
RTW_l1prod   = zeros(nt, num_trials)
RTW_sources  = zeros(nt, num_trials)

VALID = falses(nt, num_trials)
RT_FD_source      = zeros(nt, num_trials)
RT_PRE_fdnorm     = zeros(nt, num_trials)
RT_PRE_seedselect = zeros(nt, num_trials)
RT_PRE_multiseed  = zeros(nt, num_trials)
RT_PRE_yprobmix   = zeros(nt, num_trials)

RTW_paperw_eps    = fill(NaN, nt, num_trials, length(lfd_eps_vals))
RTW_lfdpp_eps     = fill(NaN, nt, num_trials, length(lfd_eps_vals))
RTW_sources_theta = fill(NaN, nt, num_trials, length(lfd_theta_mults))
RTW_l1base_eb     = fill(NaN, nt, num_trials, n_l1_eps, n_l1_beta)
RTW_l1jacfac_ma   = fill(NaN, nt, num_trials, n_l1_mu, n_l1_alpha)
RTW_l1prod_ebma   = fill(NaN, nt, num_trials, n_l1_eps, n_l1_beta, n_l1_mu, n_l1_alpha)

HP_LFDp_eps  = zeros(nt, num_trials); HP_LFDp_theta  = zeros(nt, num_trials)
HP_LFDpP_eps = zeros(nt, num_trials); HP_LFDpP_theta = zeros(nt, num_trials)

HP_L1Pg0_Dyn_eps  = zeros(nt, num_trials); HP_L1Pg0_Dyn_beta  = zeros(nt, num_trials)
HP_L1PgDyn_eps    = zeros(nt, num_trials); HP_L1PgDyn_beta    = zeros(nt, num_trials)
HP_L1PgDyn_mu     = zeros(nt, num_trials); HP_L1PgDyn_alpha   = zeros(nt, num_trials)

for (ci, c) in enumerate(targets)

    K, k, vol_K, seed_pool, actual_trials = class_seed_pool(G, ll, labels_gt, c, num_trials)

    y_binary = zeros(n)
    y_binary[K] .= 1.0

    for j in 1:actual_trials
        seed = seed_pool[j]

        #FD baseline 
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

        # Pseudo-labels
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

        tw0 = time()
        y_prob = lambda_prob .* y_prob_FD .+ (1 - lambda_prob) .* y_prob_LR
        RT_PRE_yprobmix[ci, j] = time() - tw0

        # per-trial precomputes (computed once, reused across the sweeps) 

        tw0 = time()
        wij_weights = weights_instead_of_jaccard(G, x_FD)
        RTW_wij[ci, j] = time() - tw0

        @assert lfd_eps_vals == l1_eps_vals "lfd_eps_vals must equal l1_eps_vals to share our_prob weights"
        our_prob_by_eps = Vector{Vector{Vector{Float64}}}(undef, length(l1_eps_vals))
        rtw_ourprob = 0.0
        for (ei, eps_l1) in enumerate(l1_eps_vals)
            tw0 = time()
            our_prob_by_eps[ei] = lfd_our_prob_weights(G, y_prob, eps_l1)
            dt = time() - tw0
            RTW_lfdpp_eps[ci, j, ei] = dt
            rtw_ourprob += dt
        end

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

        jac_factor_by_ma = Matrix{Vector{Vector{Float64}}}(undef, n_l1_mu, n_l1_alpha)
        rtw_l1jacfac = 0.0
        for (mi, mu_l1) in enumerate(l1_mu_vals)
            for (ai, alpha_l1) in enumerate(l1_alpha_vals)
                tw0 = time()
                jac_factor_by_ma[mi, ai] = jaccard_only_costs(G, wij_weights, alpha_l1, mu_l1)
                dt = time() - tw0
                RTW_l1jacfac_ma[ci, j, mi, ai] = dt
                rtw_l1jacfac += dt
            end
        end

        # LFDp / LFDpP: eps x theta sweep
        best_lp_f1  = 0.0; best_lp_eps  = 0.0; best_lp_th  = 0.0
        best_lpP_f1 = 0.0; best_lpP_eps = 0.0; best_lpP_th = 0.0

        rt_lp_sum  = 0.0; rt_lpP_sum = 0.0
        rtw_paperw_sum = 0.0

        for (ei_lfd, eps_lfd) in enumerate(lfd_eps_vals)
            tw0 = time()
            edge_weight_fix = lfd_paper_weights(G, y_pred, eps_lfd)
            dt = time() - tw0
            RTW_paperw_eps[ci, j, ei_lfd] = dt
            rtw_paperw_sum += dt

            edge_weight_fix_p = our_prob_by_eps[ei_lfd]

            for (ti, theta_mult) in enumerate(lfd_theta_mults)
                source_lfd = sources_by_theta[ti]

                # LFDp
                t0 = time()
                x_run = WFD(G, copy(source_lfd), sink_degree,
                            weights=edge_weight_fix, max_iters=100, epsilon=1.0e-4, rng = seed_rng)
                C_run, _ = sweepcut(G, x_run, edge_weight_z, min_size=min_output_size)
                dt = time() - t0; rt_lp_sum += dt
                RT_LFDp_all[ci, j, ei_lfd, ti] = dt
                f1 = compute_f1(C_run, K)
                F1_LFD_paper_all[ci, j, ei_lfd, ti] = f1
                if f1 > best_lp_f1
                    best_lp_f1 = f1; best_lp_eps = eps_lfd; best_lp_th = theta_mult
                end

                # LFDpP
                t0 = time()
                x_run = WFD(G, copy(source_lfd), sink_degree,
                            weights=edge_weight_fix_p, max_iters=100, epsilon=1.0e-4, rng = seed_rng)
                C_run, _ = sweepcut(G, x_run, edge_weight_z, min_size=min_output_size)
                dt = time() - t0; rt_lpP_sum += dt
                RT_LFDpP_all[ci, j, ei_lfd, ti] = dt
                f1 = compute_f1(C_run, K)
                F1_LFD_paper_prob_all[ci, j, ei_lfd, ti] = f1
                if f1 > best_lpP_f1
                    best_lpP_f1 = f1; best_lpP_eps = eps_lfd; best_lpP_th = theta_mult
                end
            end
        end

        F1_LFD_paper[ci, j]      = best_lp_f1
        F1_LFD_paper_prob[ci, j] = best_lpP_f1
        RT_LFD_paper[ci, j]      = rt_lp_sum  / n_l2_combos
        RT_LFD_paper_prob[ci, j] = rt_lpP_sum / n_l2_combos
        HP_LFDp_eps[ci, j]  = best_lp_eps;  HP_LFDp_theta[ci, j]  = best_lp_th
        HP_LFDpP_eps[ci, j] = best_lpP_eps; HP_LFDpP_theta[ci, j] = best_lpP_th
        RTW_paperw[ci, j] = rtw_paperw_sum

        # L1Pg0Dyn and L1PgDyn: eps x beta [x mu x alpha]
        best_pg0_dyn = 0.0; bst_pg0_dyn_e = 0.0; bst_pg0_dyn_b = 0.0
        rt_pg0_dyn_sum = 0.0
        n_l1_orig_combos = n_l1_eps * n_l1_beta

        best_pg_dyn = 0.0; bst_pg_dyn_e = 0.0; bst_pg_dyn_b = 0.0; bst_pg_dyn_m = 0.0; bst_pg_dyn_a = 0.0
        rt_pg_dyn_sum = 0.0
        n_l1_combos = n_l1_eps * n_l1_beta * n_l1_mu * n_l1_alpha

        rtw_l1base = 0.0
        rtw_l1prod = 0.0

        for (ei, eps_l1) in enumerate(l1_eps_vals)
            l1_weights = our_prob_by_eps[ei]
            for (bi, beta_l1) in enumerate(l1_beta_vals)
                tw0 = time()
                transport_costs_orig = beta_costs(G, l1_weights, beta_l1)
                dt = time() - tw0
                RTW_l1base_eb[ci, j, ei, bi] = dt
                rtw_l1base += dt

                #  L1Pg0Dyn (dynamic, "MB")
                t0 = time()
                C_g0_dyn = l1_metric_clustering_dynamic(G, multi_seeds, transport_costs_orig, k)
                dt = time() - t0; rt_pg0_dyn_sum += dt
                RT_L1Pg0Dyn_all[ci, j, ei, bi] = dt
                f1_g0_dyn = compute_f1(C_g0_dyn, K)
                F1_L1_Pg0_Dyn_all[ci, j, ei, bi] = f1_g0_dyn
                if f1_g0_dyn > best_pg0_dyn
                    best_pg0_dyn = f1_g0_dyn
                    bst_pg0_dyn_e = eps_l1; bst_pg0_dyn_b = beta_l1
                end

                # L1PgDyn (alpha fixed at 4, per paper) 
                for (mi, mu_l1) in enumerate(l1_mu_vals)
                    for (ai, alpha_l1) in enumerate(l1_alpha_vals)
                        tw0 = time()
                        transport_costs = multiply_weights(transport_costs_orig,
                                                           jac_factor_by_ma[mi, ai])
                        dt = time() - tw0
                        RTW_l1prod_ebma[ci, j, ei, bi, mi, ai] = dt
                        rtw_l1prod += dt

                        # L1PgDyn (dynamic, "MB-Struct")
                        t0 = time()
                        C_g_dyn = l1_metric_clustering_dynamic(G, multi_seeds, transport_costs, k)
                        dt = time() - t0; rt_pg_dyn_sum += dt
                        RT_L1PgDyn_all[ci, j, ei, bi, mi, ai] = dt
                        f1_g_dyn = compute_f1(C_g_dyn, K)
                        F1_L1_Pg_Dyn_all[ci, j, ei, bi, mi, ai] = f1_g_dyn
                        if f1_g_dyn > best_pg_dyn
                            best_pg_dyn = f1_g_dyn
                            bst_pg_dyn_e = eps_l1; bst_pg_dyn_b = beta_l1
                            bst_pg_dyn_m = mu_l1;  bst_pg_dyn_a = alpha_l1
                        end
                    end
                end
            end
        end

        F1_L1_Pg0_Dyn[ci, j] = best_pg0_dyn
        RT_L1_Pg0_Dyn[ci, j] = rt_pg0_dyn_sum / n_l1_orig_combos
        HP_L1Pg0_Dyn_eps[ci, j]  = bst_pg0_dyn_e
        HP_L1Pg0_Dyn_beta[ci, j] = bst_pg0_dyn_b

        F1_L1_Pg_Dyn[ci, j] = best_pg_dyn
        RT_L1_Pg_Dyn[ci, j] = rt_pg_dyn_sum / n_l1_combos
        HP_L1PgDyn_eps[ci, j]   = bst_pg_dyn_e; HP_L1PgDyn_beta[ci, j]  = bst_pg_dyn_b
        HP_L1PgDyn_mu[ci, j]    = bst_pg_dyn_m; HP_L1PgDyn_alpha[ci, j] = bst_pg_dyn_a

        RTW_ourprob[ci, j]  = rtw_ourprob
        RTW_lfdpp[ci, j]    = rtw_ourprob
        RTW_l1base[ci, j]   = rtw_l1base
        RTW_l1jacfac[ci, j] = rtw_l1jacfac
        RTW_l1prod[ci, j]   = rtw_l1prod
        RTW_sources[ci, j]  = rtw_sources

        @printf("  t%02d FD=%5.3f CLF=%5.3f | LFDp=%5.3f LFDpP=%5.3f | L1Pg0Dyn=%5.3f L1PgDyn=%5.3f\n",
        j,
        100*F1_FD_single[ci,j], 100*F1_CLF[ci,j],
        100*best_lp_f1, 100*best_lpP_f1,
        100*best_pg0_dyn, 100*best_pg_dyn)
        @printf("  RT(s) FD=%6.4f CLF=%6.4f | LFDp=%6.4f LFDpP=%6.4f | L1Pg0Dyn=%6.4f L1PgDyn=%6.4f\n",
        RT_FD_single[ci,j], RT_CLF[ci,j],
        RT_LFD_paper[ci,j], RT_LFD_paper_prob[ci,j],
        RT_L1_Pg0_Dyn[ci,j], RT_L1_Pg_Dyn[ci,j])
    end
end

method_keys = ["FD", "CLF", "LFDp", "LFDpP", "L1Pg0Dyn", "L1PgDyn"]

method_mat = Dict(
    "FD"       => F1_FD_single,
    "CLF"      => F1_CLF,
    "LFDp"     => F1_LFD_paper,
    "LFDpP"    => F1_LFD_paper_prob,
    "L1Pg0Dyn" => F1_L1_Pg0_Dyn,
    "L1PgDyn"  => F1_L1_Pg_Dyn,
)
rt_mat = Dict(
    "FD"       => RT_FD_single,
    "CLF"      => RT_CLF,
    "LFDp"     => RT_LFD_paper,
    "LFDpP"    => RT_LFD_paper_prob,
    "L1Pg0Dyn" => RT_L1_Pg0_Dyn,
    "L1PgDyn"  => RT_L1_Pg_Dyn,
)

class_ids_kept, class_means, class_medians, class_rt_means =
    compute_class_summaries(method_keys, method_mat, rt_mat, targets, VALID, num_trials)

print_summary_tables(method_keys, class_ids_kept, class_means, class_medians, class_rt_means;
                      width=9,
                      runtime_caption="(excludes all RTW_* weight / transport-cost build time and other preprocessing tables below)")


if !isempty(output)
    out_dir = dirname(output)
    if !isempty(out_dir) && !isdir(out_dir)
        mkpath(out_dir)
    end

    h5open(output, "w") do h5file
        create_group(h5file, "results")

        write(h5file, "results/F1_FD_single",      F1_FD_single)
        write(h5file, "results/F1_CLF",            F1_CLF)
        write(h5file, "results/F1_LFD_paper",      F1_LFD_paper)
        write(h5file, "results/F1_LFD_paper_prob", F1_LFD_paper_prob)
        write(h5file, "results/F1_L1_Pg0_Dyn",      F1_L1_Pg0_Dyn)
        write(h5file, "results/F1_L1_Pg_Dyn",       F1_L1_Pg_Dyn)

        write(h5file, "results/F1_LFD_paper_all",      F1_LFD_paper_all)
        write(h5file, "results/F1_LFD_paper_prob_all", F1_LFD_paper_prob_all)
        write(h5file, "results/F1_L1_Pg0_Dyn_all",      F1_L1_Pg0_Dyn_all)
        write(h5file, "results/F1_L1_Pg_Dyn_all",       F1_L1_Pg_Dyn_all)

        write(h5file, "results/l1_eps_vals",     l1_eps_vals)
        write(h5file, "results/l1_beta_vals",    l1_beta_vals)
        write(h5file, "results/l1_mu_vals",      l1_mu_vals)
        write(h5file, "results/l1_alpha_vals",   l1_alpha_vals)
        write(h5file, "results/lfd_eps_vals",    lfd_eps_vals)
        write(h5file, "results/lfd_theta_mults", lfd_theta_mults)

        write(h5file, "results/RT_FD_single",           RT_FD_single)
        write(h5file, "results/RT_CLF",                 RT_CLF)
        write(h5file, "results/RT_CLF_train",           RT_CLF_train)
        write(h5file, "results/RT_CLF_predict_proba",   RT_CLF_predict_proba)
        write(h5file, "results/RT_CLF_predict_cluster", RT_CLF_predict_cluster)
        write(h5file, "results/RT_CLF_train_proba",     RT_CLF_train_proba)
        write(h5file, "results/RT_CLF_train_cluster",   RT_CLF_train_cluster)
        write(h5file, "results/RT_LFD_paper",           RT_LFD_paper)
        write(h5file, "results/RT_LFD_paper_prob",      RT_LFD_paper_prob)
        write(h5file, "results/RT_L1_Pg0_Dyn",          RT_L1_Pg0_Dyn)
        write(h5file, "results/RT_L1_Pg_Dyn",           RT_L1_Pg_Dyn)

        write(h5file, "results/RT_LFDp_all",     RT_LFDp_all)
        write(h5file, "results/RT_LFDpP_all",    RT_LFDpP_all)
        write(h5file, "results/RT_L1Pg0Dyn_all", RT_L1Pg0Dyn_all)
        write(h5file, "results/RT_L1PgDyn_all",  RT_L1PgDyn_all)

        write(h5file, "results/RTW_wij",      RTW_wij)
        write(h5file, "results/RTW_paperw",   RTW_paperw)
        write(h5file, "results/RTW_lfdpp",    RTW_lfdpp)
        write(h5file, "results/RTW_ourprob",  RTW_ourprob)
        write(h5file, "results/RTW_l1base",   RTW_l1base)
        write(h5file, "results/RTW_l1jacfac", RTW_l1jacfac)
        write(h5file, "results/RTW_l1prod",   RTW_l1prod)
        write(h5file, "results/RTW_sources",  RTW_sources)

        write(h5file, "results/RT_FD_source",      RT_FD_source)
        write(h5file, "results/RT_PRE_fdnorm",     RT_PRE_fdnorm)
        write(h5file, "results/RT_PRE_seedselect", RT_PRE_seedselect)
        write(h5file, "results/RT_PRE_multiseed",  RT_PRE_multiseed)
        write(h5file, "results/RT_PRE_yprobmix",   RT_PRE_yprobmix)

        write(h5file, "results/RTW_paperw_eps",    RTW_paperw_eps)
        write(h5file, "results/RTW_lfdpp_eps",     RTW_lfdpp_eps)
        write(h5file, "results/RTW_sources_theta", RTW_sources_theta)
        write(h5file, "results/RTW_l1base_eb",     RTW_l1base_eb)
        write(h5file, "results/RTW_l1jacfac_ma",   RTW_l1jacfac_ma)
        write(h5file, "results/RTW_l1prod_ebma",   RTW_l1prod_ebma)

        for kkey in method_keys
            write(h5file, "results/RT_METHOD_ONLY_" * kkey, rt_mat[kkey])
        end

        write(h5file, "results/HP_LFDp_eps",   HP_LFDp_eps)
        write(h5file, "results/HP_LFDp_theta", HP_LFDp_theta)
        write(h5file, "results/HP_LFDpP_eps",  HP_LFDpP_eps)
        write(h5file, "results/HP_LFDpP_theta", HP_LFDpP_theta)
        write(h5file, "results/HP_L1Pg0_Dyn_eps",  HP_L1Pg0_Dyn_eps)
        write(h5file, "results/HP_L1Pg0_Dyn_beta", HP_L1Pg0_Dyn_beta)
        write(h5file, "results/HP_L1PgDyn_eps",   HP_L1PgDyn_eps)
        write(h5file, "results/HP_L1PgDyn_beta",  HP_L1PgDyn_beta)
        write(h5file, "results/HP_L1PgDyn_mu",    HP_L1PgDyn_mu)
        write(h5file, "results/HP_L1PgDyn_alpha", HP_L1PgDyn_alpha)

        write(h5file, "results/seed_rng", seed_rng)
    end
    @printf("\nSaved -> %s\n", output)
end
