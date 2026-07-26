"""
edge_weight_builders.jl

Shared edge-weight (\ell_2), SLQ, and edge-cost (\ell_1) builder functions, used across every driver script. 
"""

# Edge-weight builders
function lfd_paper_weights(G::AdjacencyList, y_pred::Vector, eps_lfd::Float64)
    weights = Vector{Vector{Float64}}(undef, G.nv)
    @inbounds for i in 1:G.nv
        nbrs = G.neighbors[i]
        w = Vector{Float64}(undef, length(nbrs))
        yi = y_pred[i]
        for j in eachindex(nbrs)
            w[j] = (yi == y_pred[nbrs[j]]) ? 1.0 : eps_lfd
        end
        weights[i] = w
    end
    return weights
end

function lfd_our_prob_weights(G::AdjacencyList, y_prob::Vector, eps_lfd::Float64)
    weights = Vector{Vector{Float64}}(undef, G.nv)
    cm = 1.0 - eps_lfd
    @inbounds for i in 1:G.nv
        nbrs = G.neighbors[i]
        w = Vector{Float64}(undef, length(nbrs))
        pi_ = y_prob[i]
        for j in eachindex(nbrs)
            w[j] = eps_lfd + cm * pi_ * y_prob[nbrs[j]]
        end
        weights[i] = w
    end
    return weights
end

# Structural edge weight, derived from the FD potential: g_uv = min(x_FD[u], x_FD[v])
function fd_min_weights(G::AdjacencyList, x_fd::AbstractVector{<:Real})
    weights = Vector{Vector{Float64}}(undef, G.nv)
    @inbounds for i in 1:G.nv
        nbrs = G.neighbors[i]
        w = Vector{Float64}(undef, length(nbrs))
        xi = Float64(x_fd[i])
        for j in eachindex(nbrs)
            s = min(xi, Float64(x_fd[nbrs[j]]))
            w[j] = s < 0.0 ? 0.0 : (s > 1.0 ? 1.0 : s)   # clamp(s, 0, 1)
        end
        weights[i] = w
    end
    return weights
end

# Element-wise product of two neighbor-aligned weight tensors (preallocated)
function multiply_weights(a::Vector{Vector{Float64}}, b::Vector{Vector{Float64}})
    @assert length(a) == length(b) "weight tensors must have equal outer length"
    out = Vector{Vector{Float64}}(undef, length(a))
    @inbounds for i in eachindex(a)
        ai = a[i]; bi = b[i]
        m = length(ai)
        @assert m == length(bi) "weight tensors must have equal inner length at node $i"
        c = Vector{Float64}(undef, m)
        for j in 1:m
            c[j] = ai[j] * bi[j]
        end
        out[i] = c
    end
    return out
end

# Base ell_1 cost: c_uv = (eta + w_uv)^(-beta)
function beta_costs(G::AdjacencyList, weights::Vector{Vector{Float64}},
                    beta::Float64, eta::Float64 = 1e-12)
    @assert beta > 0 "beta must be positive"
    @assert eta >= 0 "eta must be nonnegative"

    costs = Vector{Vector{Float64}}(undef, G.nv)
    @inbounds for i in 1:G.nv
        wi = weights[i]
        m = length(wi)
        c = Vector{Float64}(undef, m)
        for j in 1:m
            w = wi[j]
            @assert w >= 0 "weight must be nonnegative"
            c[j] = (eta + w)^(-beta)
        end
        costs[i] = c
    end
    return costs
end

# Structural-only factor: c_uv = (mu + g(u,v))^(-alpha)
function structural_only_costs(G::AdjacencyList,
                            g_weights::Vector{Vector{Float64}},
                            alpha::Float64,
                            mu::Float64)
    @assert alpha >= 0 "alpha must be nonnegative"
    @assert mu > 0 "mu must be positive"

    costs = Vector{Vector{Float64}}(undef, G.nv)
    @inbounds for i in 1:G.nv
        gi = g_weights[i]
        m = length(gi)
        c = Vector{Float64}(undef, m)
        for j in 1:m
            g_uv = gi[j]
            @assert 0.0 <= g_uv <= 1.0 "structural weight must be in [0,1]"
            c[j] = (mu + g_uv)^(-alpha)
        end
        costs[i] = c
    end
    return costs
end

# Builds a SparseMatrixCSC from this file's jagged (Vector{Vector{Float64}}) weight tensor, aligned with G.neighbors[i][j], and wraps it as the SLQ.graph object the SLQ solver expects.
# Assumes the underlying graph/weight tensor is symmetric
function adjlist_weights_to_slq_graph(G::AdjacencyList, weights::Vector{Vector{Float64}})
    I = Int[]; J = Int[]; V = Float64[]
    @inbounds for i in 1:G.nv
        nbrs = G.neighbors[i]
        wi = weights[i]
        for jj in eachindex(nbrs)
            push!(I, i); push!(J, nbrs[jj]); push!(V, wi[jj])
        end
    end
    A = sparse(I, J, V, G.nv, G.nv)
    return SLQ.graph(A)
end