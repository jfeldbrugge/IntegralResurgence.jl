# South-East rule: from adjacency (Stokes constants) to relevance (intersection numbers).
#
# The Stokes phenomenon. Along a path of deformations (a phase of k, of the time, the lapse, the
# couplings), the Borel singularities t_j = -iλ_j move, and the Laplace ray of each saddle point runs
# from t_j to the right, along the positive real axis of the singulant F_jl = t_l - t_j. When F_jl
# crosses the positive real axis, the ascent manifold of x_l sweeps through the thimble of x_j and
#     n_l ↦ n_l + μ n_j K_jl,        μ = +1 when Im F_jl rises through zero, μ = -1 when it falls,
# with K_jl = K[j, l] the Stokes constants in the convention of Berry & Howls (1991), as returned by
# `stokes_constants`: the late terms read T_N^(j) ~ (1/2πi) Σ_l K_jl Σ_m Γ(N-m) F_jl^(m-N) T_m^(l).
# `stokes_update!` applies the rule, and `southeast_path` follows it along a sampled path.
#
# The South-East rule. For an exponent f bounded from below on ℝᵈ, rotate k ↦ k e^{iθ}. At θ = π/2
# the integral is Euclidean and ℝᵈ is a union of steepest-descent manifolds of the real critical
# points: these are relevant (n_j = ±1, the sign fixed by the normalisation of the series), the complex
# critical points are not (n_j = 0). Rotating back to θ = 0 turns every singulant clockwise in the
# frame of the Laplace ray, F_jl ↦ e^{iθ} F_jl, so Im F_jl falls through zero, μ = -1, and the
# crossings are the edges pointing South-East at θ = 0, arg(t_l - t_j) ∈ [-π/2, 0], from steep to
# shallow (`southeast`):
#     n_l ↦ n_l - n_j K_jl.
# With μ = +1 the same rule reverses the rotation.
#
# Conventions in the literature. The South-East paper of Aniceto, Feldbrugge & Howls
# (arXiv:2606.28271) defines K_jk by the same late-term relation (its eq. 15) but writes the update
# with the opposite sign, n_k ↦ n_k + n_j K_jk (eqs. 44 and 46). With K from eq. 15 the minus sign
# above is the one that reproduces the integral: for the Pearcey integral q⁴ + q²/2 + q at k = 6 it
# switches on the complex saddle with n = +1 (error 2e-6 against the exact integral), the plus sign
# with n = -1 (error 3e-2). The Crew & Feldbrugge manuscript defines K_lj by S⁺ - S⁻ = K_lj I^(l),
# which equals -K_jl here, and writes the update as n_l ↦ n_l + n_j K_lj, in agreement with the rule
# above.

"""
    morse_orientation(H, T0; atol = 1e-6) -> Int

Intersection number n = ±1 of a real non-degenerate critical point in the Euclidean integral,
relative to the normalisation T0 (leading coefficient of its series, `1/√det H` in the package).
Stationary phase gives the contribution e^{-iπν/2}/√|det H| (ν the Morse index), so
n = e^{-iπν/2}/(√|det H| T0).
"""
function morse_orientation(H, T0; atol = 1e-6)
    h = eigvals(Symmetric(Float64.(real.(H))))
    minimum(abs, h) > atol || error("morse_orientation: degenerate critical point (Hessian eigenvalues $h)")
    ν = count(<(0), h)
    σ = cis(-π * ν / 2) / sqrt(prod(abs, h)) / ComplexF64(T0)
    abs(σ - round(real(σ))) < atol && abs(abs(σ) - 1) < atol ||
        error("morse_orientation: T0 = $T0 is not ±1/√det H for this real critical point (ratio $σ)")
    round(Int, real(σ))
end

"""
    initial_intersection_numbers(f, xs, T0; atol = 1e-8) -> Vector{Int}

Intersection numbers at θ = π/2 for the critical points `xs` of the polynomial f (bounded from
below on ℝᵈ): `morse_orientation` for the real critical points, 0 for the complex ones.
`T0[a]` is the normalisation of the series of `xs[a]`, as passed to `stokes_constants`.
"""
function initial_intersection_numbers(f, xs, T0; atol = 1e-8)
    vars = variables(f)
    Hpoly = differentiate(differentiate(f, vars), vars)
    map(eachindex(xs)) do a
        x = xs[a]
        all(abs(imag(c)) < atol * max(1, abs(c)) for c in x) || return 0
        xr = real.(x)
        morse_orientation([h(vars => xr) for h in Hpoly], T0[a])
    end
end

"""
    southeast_edges(Σ, K; include_vertical = false, atol = 1e-9)

Edges j → l of the adjacency graph (K[j, l] ≠ 0) pointing South-East in the Borel plane,
arg(t_l - t_j) ∈ [-π/2, 0], ordered from steep to shallow. Exactly vertical edges, crossed at the
Euclidean point θ = π/2 itself, are left out unless `include_vertical = true`.
Returns a vector of named tuples `(from = j, to = l, angle = θ, K = K[j, l])`.
"""
function southeast_edges(Σ, K; include_vertical = false, atol = 1e-9)
    n = length(Σ)
    size(K) == (n, n) || error("southeast_edges: K must be $(n)×$(n)")
    lo = include_vertical ? -π / 2 - atol : -π / 2 + atol
    edges = [(from = j, to = l, angle = angle(ComplexF64(Σ[l] - Σ[j])), K = K[j, l])
             for j in 1:n, l in 1:n if j != l && abs(K[j, l]) > 0.5]
    sort!(filter!(e -> lo <= e.angle <= atol, edges), by = e -> e.angle)
end

"""
    stokes_update!(n, K, j, l, μ) -> n

Update the intersection numbers `n` at the Stokes phenomenon in which the singulant
F_jl = t_l - t_j crosses the positive real axis, i.e. t_l crosses the Laplace ray of saddle j:

    n_l ↦ n_l + μ n_j K[j, l],

with μ = +1 when Im F_jl rises through zero along the path of deformation and μ = -1 when it falls.
`K[j, l]` is the Stokes constant in the convention of `stokes_constants` (Berry & Howls). The rule is
its own inverse along the reversed path: crossing back with -μ restores n.
"""
function stokes_update!(n, K, j, l, μ)
    μ in (1, -1) || error("stokes_update!: μ must be +1 or -1")
    n[l] += μ * n[j] * K[j, l]
    n
end

"""
    southeast(Σ, K, n0; include_vertical = false, verbose = false, atol = 1e-9)

Apply the South-East rule to the Borel singularities Σ (t_j = -iλ_j), the Stokes constants K and
the intersection numbers n0 at θ = π/2 (see `initial_intersection_numbers`); returns the
intersection numbers n at θ = 0, i.e. Ψ = Σ_j n_j Ψ^(j).

- K[j, l] = K_jl in the convention of Berry & Howls, as returned by `stokes_constants` and
  `findStokesConstants`; the update reads n_l ↦ n_l - n_j K[j, l].
- K is rounded to integers (with a warning when it is not close to integers).
- A warning is issued when a firing edge is horizontal (the integral lies on a Stokes line, where
  the jump is only half) or when two firing edges at the same angle share a saddle.

For f unbounded from below the Euclidean integral diverges; n0 must then be supplied by other
means (e.g. from a regulated exponent f + ε‖x‖⁴, see Aniceto, Feldbrugge & Howls).
"""
function southeast(Σ, K, n0; include_vertical = false, verbose = false, atol = 1e-9)
    Kint = round.(Int, real.(K))
    maximum(abs, K - Kint; init = 0.0) < 1e-3 ||
        @warn "southeast: K is not close to integers (max deviation $(maximum(abs, K - Kint)))"
    n = collect(Int, n0)
    fired = []
    for e in southeast_edges(Σ, Kint; include_vertical = include_vertical, atol = atol)
        n[e.from] == 0 && continue
        abs(e.angle) <= atol &&
            @warn "southeast: edge $(e.from) → $(e.to) is horizontal; the integral lies on a Stokes line"
        any(f -> abs(f.angle - e.angle) <= atol && !isempty(intersect((f.from, f.to), (e.from, e.to))), fired) &&
            @warn "southeast: simultaneous transitions at angle $(rad2deg(e.angle))° share a saddle; the order is ambiguous"
        verbose && println("  edge $(e.from) → $(e.to) ($(round(rad2deg(e.angle), digits = 2))°): ",
                           "n_$(e.to) = $(n[e.to]) - $(n[e.from] * e.K)")
        # rotating k back from θ = π/2 to 0 turns F_jl clockwise: Im F_jl falls through zero, μ = -1
        stokes_update!(n, Kint, e.from, e.to, -1)
        push!(fired, e)
    end
    n
end

"""
    southeast_path(Σs, K, n0; ts = 1:length(Σs), verbose = false, atol = 1e-12) -> n

Follow the intersection numbers along a path of deformations. `Σs[s]` holds the Borel singularities
t_j = -iλ_j at the path point `ts[s]`, with the saddle points in the same order at every point, and
`n0` the intersection numbers at the first point. Every crossing of the positive real axis by a
singulant F_jl = t_l - t_j between consecutive points fires `stokes_update!` with μ = +1 when Im F_jl
rises through zero and μ = -1 when it falls; the crossings apply in the order of the path, with the
crossing point located by linear interpolation. Returns the intersection numbers at the last point.

- `K[j, l]` are the Stokes constants (convention of `stokes_constants`), assumed constant along the
  path. A warning flags a higher-order Stokes phenomenon, a singularity t_k crossing the segment from
  t_j to t_l of an adjacent pair, after which K[j, l] changes and the result needs the updated K.
- Sample the path finely enough that no singulant turns through the real axis twice between two
  points, and that crossings of different pairs are ordered correctly. A warning flags two crossings
  that share a saddle point and fall between the same two points.
- A singulant that starts exactly on the real axis (a start on a Stokes line, such as the real saddle
  points of a Euclidean start) counts as having started on the side it leaves to.

Rotating k back from θ = π/2 to θ = 0, `Σs = [cis(θ) .* Σ for θ in range(π/2, 0, length = m)]` (the
Borel plane in the frame of the Laplace ray), reproduces `southeast(Σ, K, n0)`.
"""
function southeast_path(Σs, K, n0; ts = 1:length(Σs), verbose = false, atol = 1e-12)
    length(ts) == length(Σs) || error("southeast_path: ts and Σs differ in length")
    m = length(first(Σs))
    all(length(Σ) == m for Σ in Σs) || error("southeast_path: every point of the path needs $m singularities")
    size(K) == (m, m) || error("southeast_path: K must be $(m)×$(m)")
    Kint = round.(Int, real.(K))
    maximum(abs, K - Kint; init = 0.0) < 1e-3 ||
        @warn "southeast_path: K is not close to integers (max deviation $(maximum(abs, K - Kint)))"
    adjacent = [(j, l) for j in 1:m, l in 1:m if j != l && Kint[j, l] != 0]
    scale(s) = max(1, maximum(abs, Σs[s]))
    # the last point (and its side of the real axis) at which Im F_jl was clearly non-zero
    last = Dict{Tuple{Int,Int}, Int}()
    events = []
    for s in eachindex(Σs), (j, l) in adjacent
        F = ComplexF64(Σs[s][l] - Σs[s][j])
        abs(imag(F)) <= atol * scale(s) && continue
        if haskey(last, (j, l))
            r = last[(j, l)]
            Fr = ComplexF64(Σs[r][l] - Σs[r][j])
            if sign(imag(Fr)) != sign(imag(F))
                q = imag(Fr) / (imag(Fr) - imag(F))         # linear interpolation of the crossing
                if real(Fr + q * (F - Fr)) > 0
                    push!(events, (t = ts[r] + q * (ts[s] - ts[r]), from = j, to = l,
                                   μ = imag(F) > imag(Fr) ? 1 : -1, interval = (r, s)))
                end
            end
        end
        last[(j, l)] = s
    end
    sort!(events, by = e -> e.t)
    for (a, e) in enumerate(events), b in a+1:length(events)
        f = events[b]
        f.interval == e.interval && !isempty(intersect((e.from, e.to), (f.from, f.to))) && (e.from, e.to) != (f.from, f.to) &&
            @warn "southeast_path: crossings $(e.from)→$(e.to) and $(f.from)→$(f.to) share a saddle between the same two points; refine the path"
    end
    # higher-order Stokes phenomena: t_k crosses the segment between an adjacent pair (compared with the
    # last point at which t_k lies clearly off the line through t_j and t_l)
    for (j, l) in adjacent, k in 1:m
        (j < l && k ∉ (j, l)) || continue                              # once per unordered pair
        rel(p) = ComplexF64(Σs[p][k] - Σs[p][j]) / ComplexF64(Σs[p][l] - Σs[p][j])   # t_k in the frame t_j = 0, t_l = 1
        r = 0
        for s in eachindex(Σs)
            z = rel(s)
            abs(imag(z)) <= atol && continue
            if r > 0 && sign(imag(rel(r))) != sign(imag(z))
                q = imag(rel(r)) / (imag(rel(r)) - imag(z))
                0 < real(rel(r) + q * (z - rel(r))) < 1 &&
                    @warn "southeast_path: t_$(k) crosses the segment from t_$(j) to t_$(l) near t = $(ts[r] + q * (ts[s] - ts[r])) (higher-order Stokes phenomenon); K[$(j), $(l)] changes there"
            end
            r = s
        end
    end
    n = collect(Int, n0)
    for e in events
        n[e.from] == 0 && continue
        verbose && println("  t = $(round(e.t, sigdigits = 6)): $(e.from) → $(e.to), μ = $(e.μ): ",
                           "n_$(e.to) = $(n[e.to]) + $(e.μ * n[e.from] * Kint[e.from, e.to])")
        stokes_update!(n, Kint, e.from, e.to, e.μ)
    end
    n
end

"""
    relevance(f, Σ, K, T0; saddles = nothing, kwargs...)

South-East rule from start to finish for a polynomial f bounded from below on ℝᵈ: matches the
critical points (`saddles`, by default `findAllSaddles(f)`) to the Borel singularities
Σ[a] = -i f(x_a), determines the intersection numbers at θ = π/2 and applies `southeast`.
`T0[a]` must be the normalisation used in `stokes_constants` for Σ[a].
Returns `(n = n, n0 = n0, saddles = xs)` with `xs[a]` the critical point of Σ[a].
"""
function relevance(f, Σ, K, T0; saddles = nothing, atol = 1e-8, kwargs...)
    cands = saddles === nothing ? findAllSaddles(f) : saddles
    vars = variables(f)
    ts = [-im * ComplexF64(f(vars => x)) for x in cands]
    idx = [argmin(abs.(ts .- t)) for t in Σ]
    allunique(idx) || error("relevance: the critical values do not match Σ one-to-one")
    tscale = max(1, maximum(abs, Σ))
    maximum(abs.(ts[idx] .- Σ)) < 1e-6 * tscale ||
        error("relevance: some Borel singularities have no critical point (max mismatch $(maximum(abs.(ts[idx] .- Σ))))")
    xs = cands[idx]
    n0 = initial_intersection_numbers(f, xs, T0; atol = atol)
    n = southeast(Σ, K, n0; kwargs...)
    (n = n, n0 = n0, saddles = xs)
end
