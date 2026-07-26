"""
    l1_methods.jl

Dynamically stopped l1 metric-ball diffusion for local graph clustering.

Implements Algorithm 1 (dynamically stopped multi-source Dijkstra): run multi-source Dijkstra until the first complete distance group
satisfying the radius-optimality condition N_<(t*) < theta <= N_≤(t*) has been settled, and return the strict metric ball directly from the
settled order — no post-hoc breakpoint scan is needed.

Contents:
  - Binary min-heap priority queue (MinHeap), used by the search
  - pop_valid_min!: lazy-deletion pop, skips stale heap entries
  - multi_source_dijkstra_dynamic: the dynamically stopped search
  - l1_metric_clustering_dynamic: top-level cluster wrapper
  - compute_f1: evaluation utility (F1 against a ground-truth cluster; not specific to the dynamic algorithm, kept here for convenience)
"""

include("../WFD/struct.jl")


# Binary min-heap

mutable struct MinHeap
    data::Vector{Tuple{Float64,Int64}}   # (distance, node)
    n::Int
end

MinHeap() = MinHeap(Tuple{Float64,Int64}[], 0)

function heap_push!(h::MinHeap, item::Tuple{Float64,Int64})
    push!(h.data, item)
    h.n += 1
    _sift_up!(h, h.n)
end

function heap_pop!(h::MinHeap)::Tuple{Float64,Int64}
    top = h.data[1]
    h.data[1] = h.data[h.n]
    pop!(h.data)
    h.n -= 1
    if h.n > 0
        _sift_down!(h, 1)
    end
    return top
end

function _sift_up!(h::MinHeap, i::Int)
    while i > 1
        p = div(i, 2)
        if h.data[i][1] < h.data[p][1]
            h.data[i], h.data[p] = h.data[p], h.data[i]
            i = p
        else
            break
        end
    end
end

function _sift_down!(h::MinHeap, i::Int)
    while true
        smallest = i
        l = 2*i
        r = 2*i + 1
        if l <= h.n && h.data[l][1] < h.data[smallest][1]
            smallest = l
        end
        if r <= h.n && h.data[r][1] < h.data[smallest][1]
            smallest = r
        end
        if smallest != i
            h.data[i], h.data[smallest] = h.data[smallest], h.data[i]
            i = smallest
        else
            break
        end
    end
end


# Dynamic-stopping multi-source Dijkstra

"""
    pop_valid_min!(heap, visited, dist)

Pop entries from `heap` until an unvisited node whose popped distance
matches its current best-known distance is found (lazy deletion of
stale entries left behind by earlier relaxations). Returns `(d_u, u)`
for that node, or `nothing` if the heap is exhausted.
"""
function pop_valid_min!(
    heap::MinHeap,
    visited::BitVector,
    dist::Vector{Float64},
)
    while heap.n > 0
        d_u, u = heap_pop!(heap)

        if !visited[u] && d_u == dist[u]
            return d_u, u
        end
    end

    return nothing
end

"""
Run multi-source Dijkstra until the first complete distance group satisfying

    N_<(t*) < theta <= N_≤(t*)

has been settled.

`seeds` must already contain unique node indices; this function does not
deduplicate them (the only caller, `l1_metric_clustering_dynamic`, does
so before calling in).

Distances within `tol` of the first distance in a group are treated as tied.

Returns:
    dist      discovered shortest-path distances
    order     settled nodes through the boundary group
    cutoff    number of nodes strictly before the boundary group
    t_star    boundary radius

The strict metric ball is exactly order[1:cutoff].
"""
function multi_source_dijkstra_dynamic(
    G,
    seeds,
    transport_costs;
    theta::Float64,
    tol::Float64 = 1e-10,
)
    theta > 0.0 ||
        throw(ArgumentError("theta must be positive."))

    tol >= 0.0 ||
        throw(ArgumentError("tol must be nonnegative."))

    isempty(seeds) &&
        throw(ArgumentError("At least one seed is required."))

    n = G.nv
    dist = fill(Inf, n)
    visited = falses(n)
    order = Int64[]

    heap = MinHeap()

    for s in seeds
        1 <= s <= n ||
            throw(ArgumentError("Seed $s is outside the range 1:$n."))

        dist[s] = 0.0
        heap_push!(heap, (0.0, s))
    end

    have_group = false
    group_anchor = 0.0   # first distance in the current tie group
    group_start = 0      # settled-node count strictly before the current group

    while true
        item = pop_valid_min!(heap, visited, dist)

        if item === nothing
            if have_group && group_start < theta <= length(order)
                return dist, order, group_start, group_anchor
            end

            throw(DomainError(
                theta,
                "theta exceeds the number of vertices reachable " *
                "from the seed set.",
            ))
        end

        d_u, u = item

        if !have_group
            have_group = true
            group_anchor = d_u
            group_start = length(order)

        elseif d_u > group_anchor + tol
            if group_start < theta <= length(order)
                return dist, order, group_start, group_anchor
            end

            group_anchor = d_u
            group_start = length(order)
        end

        visited[u] = true
        push!(order, u)

        for j in eachindex(G.neighbors[u])
            v = G.neighbors[u][j]

            if visited[v]
                continue
            end

            c_uv = transport_costs[u][j]

            if !isfinite(c_uv) || c_uv <= 0.0
                throw(ArgumentError(
                    "Transport costs must be finite and positive; " *
                    "found $c_uv on edge ($u, $v).",
                ))
            end

            candidate = d_u + c_uv

            if candidate < dist[v]
                dist[v] = candidate
                heap_push!(heap, (candidate, Int64(v)))
            end
        end
    end
end


# Top-level cluster wrapper

"""
    l1_metric_clustering_dynamic(G, seeds, transport_costs, k_hat; tol=1e-10)

Compute the dynamically stopped l1 metric-ball cluster (Algorithm 1).

Sets the source mass to `theta = k_hat + 0.5` (the offset keeps theta strictly between integer vertex counts, selecting the smallest
maximizing breakpoint by convention) and runs multi_source_dijkstra_dynamic until the boundary distance group is settled. No post-processing sort or breakpoint scan is needed: the
strict metric ball is read directly off the settled order.
"""
function l1_metric_clustering_dynamic(
    G,
    seeds,
    transport_costs,
    k_hat::Int64;
    tol::Float64 = 1e-10,
)
    unique_seeds = unique(Int64.(seeds))
    theta_g = Float64(k_hat) + 0.5

    # Under the smallest-maximizer convention, t* = 0.
    if theta_g <= length(unique_seeds)
        return Int64[]
    end

    dist, order, cutoff, _ =
        multi_source_dijkstra_dynamic(
            G,
            unique_seeds,
            transport_costs;
            theta = theta_g,
            tol = tol,
        )

    return order[1:cutoff]
end


# Evaluation utility

function compute_f1(C::Vector{Int64}, K::Vector{Int64})
    if isempty(C) || isempty(K)
        return 0.0
    end
    set_C = Set(C)
    set_K = Set(K)
    tp = length(intersect(set_C, set_K))
    if tp == 0
        return 0.0
    end
    pr = tp / length(C)
    re = tp / length(K)
    return 2 * pr * re / (pr + re)
end
