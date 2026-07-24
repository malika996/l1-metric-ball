"""
    run_comparison_ablation_size_corruption.jl (FD, CLF, LFDp, L1Pg0Dyn, L1PgDyn)
    k_hat   = round(Int, gamma * k)   
    vol_hat = gamma * vol_K            

    Both are clamped: k_hat in [1, n]; vol_hat in [1.0, vol(G)].
    The sweep covers 5/10/15/20/25% under- and over-estimation.

    FD and CLF have no hyperparameters and no size estimate; computed once
    per trial, constant across the gamma sweep.

    LFDp: ell_2-Hard, fixed eps/theta_mult, driven by the corrupted volume
    estimate vol_hat.

    L1Pg0Dyn / L1PgDyn: ell_1 metric-ball diffusion with dynamic-stopping search (l1_metric_clustering_dynamic), driven by the corrupted node-count
    estimate k_hat. L1Pg0Dyn uses the probability-only cost; L1PgDyn adds the structural (Jaccard-replacement) factor. 
    Matches "MB" / "MB-Struct" in the paper

    Every method's F1 and runtime are stored per (class, trial, gamma) and
    written to HDF5 at full trial-level resolution.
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

const EPS_FIXED        = 0.01
const BETA_FIXED       = 4.0
const MU_FIXED         = 0.01
const ALPHA_FIXED      = 4.0
const THETA_MULT_FIXED = 2.0

const UNDER_PCTS = [0.05, 0.10, 0.15, 0.20, 0.25]
const OVER_PCTS  = [0.05, 0.10, 0.15, 0.20, 0.25]

const GAMMA_VALS = sort(vcat(
    [1.0 - p for p in UNDER_PCTS],
    [1.0],
    [1.0 + p for p in OVER_PCTS],
))
n_gamma = length(GAMMA_VALS)
gamma_one_idx = findfirst(==(1.0), GAMMA_VALS)

const GAMMA_PCT_LABELS = [Int(round(100*(g-1))) for g in GAMMA_VALS]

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
         "_trials_$(num_trials)_seeds_$(num_seeds)_pseudo_$(num_pseudo)_lambda_$(lambda_prob)_seed_rng_$(seed_rng)_gamma_sweep_$(target_start)-$(target_end)_dynamic.h5"

Random.seed!(seed_rng)
@printf("RNG seed: %d\n", seed_rng)
@printf("Fixed hyperparameters: eps=%.3f beta=%.1f mu=%.2f alpha=%.1f theta_mult=%.1f\n",
        EPS_FIXED, BETA_FIXED, MU_FIXED, ALPHA_FIXED, THETA_MULT_FIXED)
@printf("Gamma sweep: %s\n", string(GAMMA_VALS))
@printf("Pct sweep  : %s\n", string(GAMMA_PCT_LABELS))

G, ll, X, labels_gt, n, num_classes = load_dataset(dataset)

const VOL_G = sum(G.degree)
@printf("Total graph volume vol(G) = %d\n", VOL_G)

Z = zeros(n, 1)
edge_weight_z = edge_weights(G, Z, 0.0)

min_output_size = 100
sink_degree = [Float64(d) for d in G.degree]

target_end_resolved = target_end > 0 ? min(target_end, num_classes) : num_classes
targets = collect(target_start:target_end_resolved)
nt = length(targets)

sweep_keys = ["LFDp", "L1Pg0Dyn", "L1PgDyn"]

F1_FD  = fill(NaN, nt, num_trials)
F1_CLF = fill(NaN, nt, num_trials)
RT_FD  = fill(NaN, nt, num_trials)
RT_CLF = fill(NaN, nt, num_trials)

F1_LFDp     = fill(NaN, nt, num_trials, n_gamma)
F1_L1Pg0Dyn = fill(NaN, nt, num_trials, n_gamma)
F1_L1PgDyn  = fill(NaN, nt, num_trials, n_gamma)

RT_LFDp     = fill(NaN, nt, num_trials, n_gamma)
RT_L1Pg0Dyn = fill(NaN, nt, num_trials, n_gamma)
RT_L1PgDyn  = fill(NaN, nt, num_trials, n_gamma)

K_TRUE    = fill(NaN, nt, num_trials)
VOLK_TRUE = fill(NaN, nt, num_trials)

n_khat_clamped   = 0
n_volhat_clamped = 0

VALID = falses(nt, num_trials)

for (ci, c) in enumerate(targets)

    K, k, vol_K, seed_pool, actual_trials = class_seed_pool(G, ll, labels_gt, c, num_trials)

    y_binary = zeros(n)
    y_binary[K] .= 1.0

    for j in 1:actual_trials
        seed = seed_pool[j]
        K_TRUE[ci, j]    = k
        VOLK_TRUE[ci, j] = vol_K

        source_init = zeros(n)
        source_init[seed] = 10.0 * vol_K

        t0 = time()
        x_init = WFD(G, source_init, sink_degree,
                     weights=edge_weight_z, max_iters=100, epsilon=1.0e-4, rng = seed_rng)
        C_init, _ = sweepcut(G, x_init, edge_weight_z, min_size=min_output_size)
        RT_FD[ci, j] = time() - t0
        F1_FD[ci, j] = compute_f1(C_init, K)

        max_x_init = maximum(x_init)
        y_prob_FD = x_init ./ max_x_init
        x_FD = y_prob_FD

        k_pseudo = min(num_pseudo, length(x_init))
        pos_ids = partialsortperm(x_init, 1:k_pseudo, rev=true)
        neg_ids = partialsortperm(x_init, 1:k_pseudo)

        train_ids = vcat(pos_ids, neg_ids)
        X_train   = X[train_ids, :]
        y_train   = y_binary[train_ids]

        if length(unique(y_train)) < 2
            @printf("  Trial %d: degenerate pseudo-labels, skipping\n", j)
            continue
        end
        VALID[ci, j] = true

        clf = LogisticRegression(C=1.0, tol=1e-6, class_weight="balanced",
                                 max_iter=1000, solver="lbfgs")

        t0 = time()
        clf.fit(X_train, y_train)
        y_prob_LR = clf.predict_proba(X)[:, 2]
        y_pred = Int64.(y_prob_LR .>= 0.5)
        C_clf = findall(x -> x == 1, y_pred)
        RT_CLF[ci, j] = time() - t0
        F1_CLF[ci, j] = compute_f1(C_clf, K)

        multi_seeds = copy(pos_ids)[1:num_seeds]
        vol_seeds   = sum(G.degree[multi_seeds])

        y_prob = lambda_prob .* y_prob_FD .+ (1 - lambda_prob) .* y_prob_LR

        edge_weight_fix  = lfd_paper_weights(G, y_pred, EPS_FIXED)
        our_prob_weights = lfd_our_prob_weights(G, y_prob, EPS_FIXED)
        wij_weights      = weights_instead_of_jaccard(G, x_FD)

        transport_costs_orig = beta_costs(G, our_prob_weights, BETA_FIXED)
        jac_factor            = jaccard_only_costs(G, wij_weights, ALPHA_FIXED, MU_FIXED)
        transport_costs_geom  = multiply_weights(transport_costs_orig, jac_factor)

        for (gi, gamma) in enumerate(GAMMA_VALS)

            k_hat_raw = round(Int, gamma * k)
            if k_hat_raw < 1 || k_hat_raw > n
                global n_khat_clamped += 1
            end
            k_hat = clamp(k_hat_raw, 1, n)

            vol_hat_raw = gamma * vol_K
            if vol_hat_raw < 1.0 || vol_hat_raw > Float64(VOL_G)
                global n_volhat_clamped += 1
            end
            vol_hat = clamp(vol_hat_raw, 1.0, Float64(VOL_G) - 1e-6)

            source_lfd = zeros(n)
            if vol_seeds > 0
                source_lfd[multi_seeds] = THETA_MULT_FIXED * vol_hat / vol_seeds .* G.degree[multi_seeds]
            else
                source_lfd[seed] = THETA_MULT_FIXED * vol_hat
            end

            t0 = time()
            x_run = WFD(G, copy(source_lfd), sink_degree,
                        weights=edge_weight_fix, max_iters=100, epsilon=1.0e-4, rng = seed_rng)
            C_run, _ = sweepcut(G, x_run, edge_weight_z, min_size=min_output_size)
            RT_LFDp[ci, j, gi] = time() - t0
            F1_LFDp[ci, j, gi] = compute_f1(C_run, K)

            t0 = time()
            C_pg0dyn = l1_metric_clustering_dynamic(G, multi_seeds, transport_costs_orig, k_hat)
            RT_L1Pg0Dyn[ci, j, gi] = time() - t0
            F1_L1Pg0Dyn[ci, j, gi] = compute_f1(C_pg0dyn, K)

            t0 = time()
            C_pgdyn = l1_metric_clustering_dynamic(G, multi_seeds, transport_costs_geom, k_hat)
            RT_L1PgDyn[ci, j, gi] = time() - t0
            F1_L1PgDyn[ci, j, gi] = compute_f1(C_pgdyn, K)
        end

        @printf("  t%02d | FD=%5.3f CLF=%5.3f | 0%% -> LFDp=%5.3f L1Pg0Dyn=%5.3f L1PgDyn=%5.3f\n",
                j, 100*F1_FD[ci, j], 100*F1_CLF[ci, j],
                100*F1_LFDp[ci, j, gamma_one_idx],
                100*F1_L1Pg0Dyn[ci, j, gamma_one_idx],
                100*F1_L1PgDyn[ci, j, gamma_one_idx])
    end
end

@printf("\nClamp diagnostics: k_hat clamped %d times, vol_hat clamped %d times (out of %d total gamma evaluations)\n",
        n_khat_clamped, n_volhat_clamped, nt * num_trials * n_gamma)

class_ids_kept = Int64[]
class_means_fd  = Float64[]
class_means_clf = Float64[]
class_rt_fd     = Float64[]
class_rt_clf    = Float64[]

class_means_by_gamma = Dict(k => fill(NaN, nt, n_gamma) for k in sweep_keys)
class_rt_means_by_gamma = Dict(k => fill(NaN, nt, n_gamma) for k in sweep_keys)

sweep_mat = Dict(
    "LFDp"      => F1_LFDp,
    "L1Pg0Dyn"  => F1_L1Pg0Dyn,
    "L1PgDyn"   => F1_L1PgDyn,
)
sweep_rt_mat = Dict(
    "LFDp"      => RT_LFDp,
    "L1Pg0Dyn"  => RT_L1Pg0Dyn,
    "L1PgDyn"   => RT_L1PgDyn,
)

for (ci, c) in enumerate(targets)
    active = findall(j -> VALID[ci, j], 1:num_trials)
    if isempty(active); continue; end
    push!(class_ids_kept, c)

    push!(class_means_fd,  mean(F1_FD[ci, active]))
    push!(class_means_clf, mean(F1_CLF[ci, active]))
    push!(class_rt_fd,     mean(RT_FD[ci, active]))
    push!(class_rt_clf,    mean(RT_CLF[ci, active]))

    for kkey in sweep_keys
        for gi in 1:n_gamma
            class_means_by_gamma[kkey][ci, gi]    = mean(sweep_mat[kkey][ci, active, gi])
            class_rt_means_by_gamma[kkey][ci, gi] = mean(sweep_rt_mat[kkey][ci, active, gi])
        end
    end
end

@printf("\n%s\n", "-"^90)
@printf("REFERENCE (size-estimation-free) BASELINES -- MEAN F1 over classes\n")
@printf("%s\n", "-"^90)
@printf("FD  = %.4f   (RT = %.4f s)\n", mean(class_means_fd),  mean(class_rt_fd))
@printf("CLF = %.4f   (RT = %.4f s)\n", mean(class_means_clf), mean(class_rt_clf))

@printf("\n%s\n", "-"^90)
@printf("MEAN F1 vs SIZE-MISESTIMATION %% (negative = underestimate, positive = overestimate)\n")
@printf("%s\n", "-"^90)
header = "  pct  | " * join([@sprintf("%9s", k) for k in sweep_keys], " ")
@printf("%s\n", header)
for (gi, gamma) in enumerate(GAMMA_VALS)
    row_vals = [mean(filter(!isnan, class_means_by_gamma[k][:, gi])) for k in sweep_keys]
    row = @sprintf("%+5d%% | ", GAMMA_PCT_LABELS[gi]) * join([@sprintf("%9.4f", 100*v) for v in row_vals], " ")
    @printf("%s\n", row)
end

@printf("\n%s\n", "-"^90)
@printf("MEAN RUNTIME (s) vs SIZE-MISESTIMATION %%\n")
@printf("%s\n", "-"^90)
@printf("%s\n", header)
for (gi, gamma) in enumerate(GAMMA_VALS)
    row_vals = [mean(filter(!isnan, class_rt_means_by_gamma[k][:, gi])) for k in sweep_keys]
    row = @sprintf("%+5d%% | ", GAMMA_PCT_LABELS[gi]) * join([@sprintf("%9.5f", v) for v in row_vals], " ")
    @printf("%s\n", row)
end

if !isempty(output)
    out_dir = dirname(output)
    if !isempty(out_dir) && !isdir(out_dir)
        mkpath(out_dir)
    end

    h5open(output, "w") do h5file
        create_group(h5file, "results")

        write(h5file, "results/F1_FD",  F1_FD)
        write(h5file, "results/F1_CLF", F1_CLF)
        write(h5file, "results/RT_FD",  RT_FD)
        write(h5file, "results/RT_CLF", RT_CLF)

        write(h5file, "results/F1_LFDp",     F1_LFDp)
        write(h5file, "results/F1_L1Pg0Dyn", F1_L1Pg0Dyn)
        write(h5file, "results/F1_L1PgDyn",  F1_L1PgDyn)

        write(h5file, "results/RT_LFDp",     RT_LFDp)
        write(h5file, "results/RT_L1Pg0Dyn", RT_L1Pg0Dyn)
        write(h5file, "results/RT_L1PgDyn",  RT_L1PgDyn)

        write(h5file, "results/K_TRUE",     K_TRUE)
        write(h5file, "results/VOLK_TRUE",  VOLK_TRUE)
        write(h5file, "results/gamma_vals", GAMMA_VALS)
        write(h5file, "results/gamma_pct_labels", GAMMA_PCT_LABELS)
        write(h5file, "results/vol_G", VOL_G)

        write(h5file, "results/n_khat_clamped",   n_khat_clamped)
        write(h5file, "results/n_volhat_clamped", n_volhat_clamped)

        write(h5file, "results/eps_fixed",        EPS_FIXED)
        write(h5file, "results/beta_fixed",       BETA_FIXED)
        write(h5file, "results/mu_fixed",         MU_FIXED)
        write(h5file, "results/alpha_fixed",      ALPHA_FIXED)
        write(h5file, "results/theta_mult_fixed", THETA_MULT_FIXED)

        write(h5file, "results/seed_rng", seed_rng)
    end
    @printf("\nSaved -> %s\n", output)
end
