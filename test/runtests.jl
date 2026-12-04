using IntegralResurgence
using DynamicPolynomials, MultivariatePolynomials, LinearAlgebra
using CairoMakie                                   # loads the plotting extension
using Test

# The one-dimensional Lorentzian lens (y = β = 1),
#
#     Ψ(k) = √(k/2πi) ∫ exp(ik f(x)) dx,    f(x) = (x - y)²/2 + β/(1 + x²),
#
# in its polynomial lift f(x₁, x₂, x₃) = P(x₁) x₂ + x₃ (x₂ Q(x₁) - 1), with P = 2β + (1 + x₁²)(x₁ - y)²
# and Q = 2(1 + x₁²), the example of Sec. VII B (The Lorentzian lens) of Crew & Feldbrugge, "Asymptotic
# evaluation of multidimensional oscillatory integrals", arXiv:2610.22767. The test covers the saddle
# points, the Gauss-Manin system, Borel-Padé, the Stokes constants, the South-East rule and the
# Borel-Padé, superasymptotic and hyperasymptotic approximations of the integral.

setprecision(BigFloat, 512)

# progress messages with the elapsed time
const t_start = time()
progress(msg) = (println("[", lpad(round(time() - t_start, digits = 1), 6), " s] ", msg); flush(stdout))

y, β = 1, 1
@polyvar x1 x2 x3 monomial_order = Graded{MultivariatePolynomials.Reverse{InverseLexOrder}}
PP = 2β + (1 + x1^2) * (x1 - y)^2
QQ = 2 * (1 + x1^2)
f = PP * x2 + x3 * (x2 * QQ - 1)

vars = variables(f)
hessian = differentiate(differentiate(f, vars), vars)

# one-dimensional exponent, its second derivative and the exact integral along the real line,
# tilted by 45° for large |x|
fd(x)  = (x - y)^2 / 2 + β / (1 + x^2)
d2f(x) = 1 - 2β * (1 - 3x^2) / (1 + x^2)^3
function exact(k; h = 1e-4, L = 14)
    w(s)  = 0.5 * (1 + tanh((s - y)^2 - 25))
    dw(s) = 0.5 * (1 - tanh((s - y)^2 - 25)^2) * 2(s - y)
    acc = zero(ComplexF64)
    for s in (y - L):h:(y + L)
        x  = s + im * (s - y) * w(s)
        acc += exp(im * k * fd(x)) * (1 + im * (w(s) + (s - y) * dw(s)))
    end
    sqrt(k / (2π * im)) * acc * h
end

# Stokes constants of the paper (rows l, columns j, thimbles normalised by 1/√f''(x_j)), with the
# saddle points labelled by their Borel singularities t = -iλ: Re t > 1, Re t < -1, the real saddle
# point (Re t = 0), 0 < Re t < 1 and -1 < Re t < 0
paper_label(t) = real(t) > 1 ? 1 : real(t) < -1 ? 2 : abs(real(t)) < 1e-6 ? 3 : real(t) > 0 ? 4 : 5
Kpaper = [ 0  0 -1  2 -1;
           0  0  1  1 -2;
           1 -1  0 -1  1;
          -2 -1  1  0  1;
           1  2 -1 -1  0]

@testset "IntegralResurgence.jl: Lorentzian lens" begin

    # ---------------------------------------------------------------- saddle points
    progress("finding and refining the saddle points")
    saddles = sort(findAllSaddles(f), by = p -> abs.(f(p)))
    saddles = [refineSaddle(f, sd)[1] for sd in saddles]
    T0s = [1 / sqrt(det([h(p) for h in hessian])) for p in saddles]
    u = f.(saddles)

    @testset "saddle points" begin
        @test length(saddles) == 5
        @test all(norm(ComplexF64.([g(p) for g in differentiate(f, vars)])) < 1e-30 for p in saddles)
        # the x₁ coordinates are the critical points of the one-dimensional exponent
        @test all(abs(ComplexF64(fd(p[1]) - f(p))) < 1e-12 for p in saddles)
    end

    # ---------------------------------------------------------------- Gauss-Manin system
    progress("computing the Gauss-Manin system")
    GM = GaussManin(f)

    @testset "Gauss-Manin system" begin
        @test GM.n == 5
        # the matrices of the Gauss-Manin system in the good basis of the paper (Sec. VII B),
        # ϕ = (1, x₁, -1/2 + 2x₂, 2x₃ + 4x₂ - 2x₁, 4x₁x₂)
        @test GM.M == Rational{BigInt}[ 1//2  -1   1    -1//2   0;
                                        1      0   0     1//2   1;
                                        5//4   1   1//2  3//4  -1//2;
                                       -3//2   0   1     0      1//2;
                                       -2      2   2     0      0]
        @test GM.B == Diagonal(Rational{BigInt}[1, 1, 2, 3//2, 2])     # paper, Sec. VII B
        # the eigenvalues of M are the critical values
        @test abs(ComplexF64(tr(GM.M) - sum(u))) < 1e-30
        @test all(minimum(abs.(u .- λ)) < 1e-30 for λ in GM.λs)
        # the residues of the Fuchsian system are nilpotent
        @test all(abs(tr(R)) < 1e-30 for R in GM.Rs)
    end

    # ---------------------------------------------------------------- asymptotic series
    progress("computing the asymptotic series")
    # The fourth basis element ϕ₄ = 2x₃ + 4x₂ - 2x₁ generates the series of the one-dimensional lens,
    # normalised by its leading term 1/√f''(x_j)
    M = 120
    lens = map(1:GM.n) do j
        λ, μ, Ts = asymptotic(j, GM, M)
        x  = saddles[argmin(abs.(u .- λ))][1]
        T0 = 1 / sqrt(d2f(Complex{BigFloat}(x)))
        (λ = λ, μ = μ, x = x, T = T0 .* Ts[4, :] ./ Ts[4, 1], v = ComplexF64.(T0 .* Ts[:, 1] ./ Ts[4, 1]))
    end
    Σ  = ComplexF64[-im * s.λ for s in lens]
    Rs = [ComplexF64.(R) for R in GM.Rs]
    p  = sortperm(paper_label.(Σ))                   # p[a] = index (in GM.λs) of the saddle a of the paper
    # expected Stokes constants in the Berry & Howls convention, GM.λs order: K_jl = -K_lj of the paper
    Kref = zeros(Int, 5, 5); Kref[p, p] = -permutedims(Kpaper)

    @testset "asymptotic series" begin
        # transseries of the lifted integral (component 1), ordered as GM.λs
        trans = transseries(f, GM, 20; saddles = saddles)
        @test trans isa Vector{Expansion} && length(trans) == 5
        @test all(abs(ComplexF64(trans[j].f₀ + im * GM.λs[j])) < 1e-30 for j in 1:5)
        @test all(length(s.Ts) == 21 for s in trans)
        @test all(abs(s.μ) < 1e-30 for s in lens)
        @test all(length(s.T) == M + 1 for s in lens)
        # the late terms diverge at the rate of the nearest adjacent Borel singularity
        @test sort(paper_label.(Σ)) == 1:5
        F = singulants(Σ, Kref)
        @test all(isapprox(divergence_rate(lens[j].T; tail = 10), F[j]; rtol = 0.1) for j in 1:5)
    end

    # ---------------------------------------------------------------- Borel-Padé adjacency
    progress("Borel-Padé poles and Stokes constants")
    @testset "Borel-Padé" begin
        bp_trans = map(1:GM.n) do j
            λ, μ, Ts = asymptotic(j, GM, 100)
            index = argmin(abs.(u .- λ))
            Expansion(saddles[index], -im * λ, μ, sqrt(big(im)) .* T0s[index] .* Ts[1, :])
        end
        poles = [findPoles(s) for s in bp_trans]
        @test all(length(poles[j]) == 49 for j in 1:5)
        K_bp = round.(Int, real.(findStokesConstants(bp_trans)))
        # the detected edges belong to the adjacency graph of the Fuchsian system
        # (findStokesConstants and stokes_constants share the Berry & Howls convention)
        @test count(!iszero, K_bp) >= 4
        @test all((K_bp .!= 0) .<= (Kref .!= 0))
        @test plotAdjacencyPoles(bp_trans, K_bp, poles) isa Tuple
    end

    # ---------------------------------------------------------------- Stokes constants
    progress("Stokes constants from the Fuchsian system")
    # leading vectors normalised such that their fourth component is the leading lens coefficient
    vs = [s.v for s in lens]
    Kmat = stokes_constants(Σ, Rs, 6; vs = vs, method = :matrix)
    K = round.(Int, real.(Kmat))

    @testset "Stokes constants" begin
        @test maximum(abs, Kmat - K) < 1e-10
        @test K == Kref                                              # Berry & Howls convention
        @test K == -transpose(K)
        @test plotStokesGraphGM(Σ, K) isa Tuple
        @test plotAdjacencyGM(Σ, K) isa Tuple
    end

    # ---------------------------------------------------------------- conventions (Pearcey integral)
    progress("Borel-Padé and Fuchsian Stokes constants: conventions (Pearcey integral)")
    @testset "Stokes constant conventions" begin
        @polyvar q
        fP = q^4 + 1//2 * q^2 + q
        s7 = sqrt(big(7))
        sP = [[complex(-big(1)/2)], [(1 - s7 * im)/4], [(1 + s7 * im)/4]]
        GMP = GaussManin(fP)
        tP = transseries(fP, GMP, 40; saddles = sP)
        ΣP = ComplexF64[s.f₀ for s in tP]
        T0P = ComplexF64[s.Ts[1] for s in tP]
        KP = round.(Int, real.(stokes_constants(ΣP, [ComplexF64.(R) for R in GMP.Rs], 0; T0 = T0P, method = :matrix)))
        KbpP = round.(Int, real.(findStokesConstants(tP, 1e-2)))
        @test KbpP == KP                                             # same convention
        nP = relevance(fP, ΣP, KP, T0P; saddles = sP)
        @test southeast(ΣP, KbpP, nP.n0) == nP.n
    end

    # ---------------------------------------------------------------- South-East rule
    progress("South-East rule")
    # the lifted exponent is unbounded from below: start from the real minimum x₃ of the 1D exponent
    n0 = [abs(imag(ComplexF64(s.x))) < 1e-10 ? 1 : 0 for s in lens]
    n  = southeast(Σ, K, n0)

    @testset "South-East rule" begin
        @test n0[p] == [0, 0, 1, 0, 0]
        @test n[p] == [0, 0, 1, 1, 0]                                # paper: Ψ = Ψ⁽³⁾ + Ψ⁽⁴⁾
    end

    # ---------------------------------------------------------------- approximations
    progress("approximations of the integral")
    expansions = [Expansion(s.x, -im * s.λ, s.μ, s.T) for s in lens]
    borel_pade(k) = sum(n[j] * exp(im * k * ComplexF64(lens[j].λ)) *
                        ComplexF64(BorelPadeResum(expansions[j], k)[1]) for j in 1:5 if n[j] != 0)

    @testset "approximations, k = $k" for k in (4.0, 8.0)
        progress("  k = $k: exact integral, Borel-Padé, superasymptotic and hyperasymptotic (levels 1, 2)")
        Ψ   = exact(k)
        sup = superasymptotic(expansions, n, Σ, K, k)
        eSA = abs(Ψ - sup.value)
        eH1 = abs(Ψ - hyperasymptotic(expansions, n, Σ, K, k; level = 1).value)
        eH2 = abs(Ψ - hyperasymptotic(expansions, n, Σ, K, k; level = 2).value)
        @test abs(Ψ - borel_pade(k)) < 1e-10
        @test eSA < 10 * sup.error
        @test eH1 < eSA / 5
        @test eH2 < eH1 / 5
    end

    # hyperasymptotics in the precision of k: BigFloat agrees with double precision, and level 2 is not
    # limited by the double-precision quadratures
    @testset "extended precision, k = 4" begin
        progress("  k = 4 in BigFloat (levels 1, 2)")
        Ψ = exact(4.0)
        h1F = hyperasymptotic(expansions, n, Σ, K, 4.0; level = 1).value
        h2F = hyperasymptotic(expansions, n, Σ, K, 4.0; level = 2).value
        h1B = hyperasymptotic(expansions, n, Σ, K, big"4.0"; level = 1, rtol = big"1e-30").value
        h2B = hyperasymptotic(expansions, n, Σ, K, big"4.0"; level = 2, rtol = big"1e-30").value
        @test h1B isa Complex{BigFloat} && h2B isa Complex{BigFloat}
        @test abs(h1B - h1F) < 1e-12
        @test abs(h2B - h2F) < 1e-10
        @test abs(Ψ - h2B) < 2 * abs(Ψ - h2F) + 1e-12
    end
end

# Exponential integral in BigFloat (continued fraction and series) against SpecialFunctions, in both
# half-planes and close to the negative real axis. At 512 bits SpecialFunctions is accurate to about 1e-99
# here (against a 1536-bit reference), the continued fraction and series to about 1e-170.
@testset "exponential integral in BigFloat" begin
    for (m, z) in ((1, 0.3 + 0.2im), (5, 0.8 - 0.5im), (20, -14.5 + 37.3im), (30, -29.0 + 1.0im), (40, 25.0 + 0.0im),
                   (12, -3.0 + 0.01im), (60, -50.0 - 20.0im), (3, 0.5 + 90.0im))
        zb = Complex{BigFloat}(z)
        ref = IntegralResurgence.SpecialFunctions.expint(m, zb)
        @test abs(IntegralResurgence._expint(m, zb) - ref) < 1e-90 * abs(ref)
    end
end

# A singular point close to the segment σ_i → σ_j is passed on the side of the segment, in both
# directions, so that the keyhole paths of K_{j←i} and K_{i←j} are homotopic to the same segment.
@testset "keyhole paths around a nearby singular point" begin
    for σ3 in (1 + 0.01im, 1 - 0.01im), (i, j) in ((1, 2), (2, 1))
        γ, _ = IntegralResurgence.keyhole_paths(ComplexF64[0, 2, σ3], i, j)
        arcpts = [z for z in γ if abs(z - σ3) < 0.5]
        @test all(sign(imag(z - σ3)) == -sign(imag(σ3)) for z in arcpts if abs(real(z - σ3)) < 0.1)
    end
end

# Direction of the Laplace ray around Padé's cut system, on synthetic pole sets: a free direction, a
# radial cut along the ray (Stokes line), a curved arc of poles across the ray (dense and sparse), a
# Froissart doublet.
@testset "Laplace direction around Padé poles" begin
    dir(p, z = ComplexF64[]; kw...) = IntegralResurgence.laplace_direction(p, z, 0.0; kw...)
    @test dir([1.0im, -2.0 + 0im]) == (0.0, 0.0)
    δθ, w = dir([2.0 + 0im, 3.0 + 0im, 2.0im])
    @test abs(δθ - π / 4) < 0.01 && w < 0.04                       # lateral sum, as before
    arc = [cis(θ) * (1 + 0.1m) for (m, θ) in enumerate(range(-0.5, 0.4, length = 20))]
    δa, wa = dir(arc)
    δb, _  = dir(arc; side = :below)
    @test δa > 0.41 && δb < -0.51 && wa > 0.85                      # past either edge of the arc
    sparse = [cis(θ) * (1 + 0.1m) for (m, θ) in enumerate(range(-0.5, 0.4, length = 6))]
    @test dir(sparse)[1] > 0.41                                     # gaps between the poles are bridged
    @test dir([2.0 + 0im], [2.0 + 1e-12im]) == (0.0, 0.0)           # Froissart doublet ignored
end

# A Laplace ray that crosses Padé's (curved, Chebotarev) cut system: the saddle point x = -1 of x⁴/4 + x
# has two adjacent singularities at ±0.65 - 1.125i, and for arg k = 80° the ray arg t = -80° passes
# between them and crosses the arcs that join them. BorelPadeResum(transseries, j, K, k) bends around the
# cuts and adds the Stokes jump. Bending above (around +0.65 - 1.125i) and below (around -0.65 - 1.125i)
# involves different jumps and must agree. The single series cannot add the jump: unguarded, it bends and
# lands in the neighbouring sector (off by the jump, ~1e-4); with the guard it stays on the ray, since the
# crossing costs less than the jump, and lands within the error of the crossing (~1e-7).
@testset "Borel-Padé around Padé's cut system" begin setprecision(BigFloat, 128) do   # fast: 41 coefficients
    progress("Borel-Padé around Padé's cut system (x⁴/4 + x)")
    @polyvar q
    fq = q^4 / 4 + q
    GMq = GaussManin(fq)
    tq = transseries(fq, GMq, 40; saddles = [[cis(BigFloat(π) * (2m + 1) / 3)] for m in 0:2])
    Σq = ComplexF64[s.f₀ for s in tq]
    Kq = round.(Int, real.(stokes_constants(Σq, [ComplexF64.(R) for R in GMq.Rs], 0;
                                            T0 = ComplexF64[s.Ts[1] for s in tq], method = :matrix)))
    j = argmin([abs(s.x[1] + 1) for s in tq])
    k = 8 * cis(deg2rad(80))
    Sa, _ = BorelPadeResum(tq, j, Kq, k; side = :above, rtol = 1e-11)
    Sb, _ = BorelPadeResum(tq, j, Kq, k; side = :below, rtol = 1e-11)
    Sbent = @test_logs (:warn, r"crosses Padé's cut system") BorelPadeResum(tq[j], k; rtol = 1e-11, guard = false)[1]
    Sray  = @test_logs (:warn, r"integrating along it all the same") BorelPadeResum(tq[j], k; rtol = 1e-11)[1]
    @test abs(Sa - Sb) < 1e-9                                       # the two jumps differ by ~1e-4
    @test abs(Sbent - Sa) > 1e-6                                    # the Stokes jump is not negligible
    @test abs(Sray - Sa) < 1e-6                                     # the guard: only the crossing error
    @test BorelPadeResum(tq, j, Kq, 6.0)[1] == BorelPadeResum(tq[j], 6.0)[1]   # no crossing: unchanged
end end

# A cut crossed far out against an adjacent singularity close by: the series of the forward worldline of the
# Sauter pulse just before its Stokes line (test/data/sauter_borel_series.txt). Padé's cut system meets the
# real ray only at |t| ≈ 7.3, while the cut of the adjacent singularity starts at 1.31 + 0.61i. Rotating
# around the far crossing would sweep across that cut and add its Stokes jump (≈ e^{-1.31 k}); the guard
# keeps the ray on the real axis, where the sum agrees with the Laplace integral along it.
@testset "Laplace ray guard: far crossing, near singularity" begin setprecision(BigFloat, 256) do
    progress("Laplace ray guard (Sauter series)")
    lines = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "data", "sauter_borel_series.txt")))
    a = [complex(parse(BigFloat, split(l)[1]), parse(BigFloat, split(l)[2])) for l in lines]
    e = Expansion(nothing, 0, 0, a)
    k = big"4.0"
    o = length(a) ÷ 2 - 1
    num, den = IntegralResurgence.TaylorToPade(IntegralResurgence.BorelTransform(a, big"1"), o, o)
    ray = IntegralResurgence.quadgk(t -> k * exp(-k * t) * IntegralResurgence.PadeEvaluate(num, den, t),
                                    big(0), big(Inf); rtol = big"1e-40", order = 40)[1]
    v = @test_logs (:warn, r"integrating along it all the same") BorelPadeResum(e, k; rtol = big"1e-30")[1]
    @test abs(v - ray) < 1e-30
    w = @test_logs (:warn, r"crosses Padé's cut system") BorelPadeResum(e, k; rtol = big"1e-30", guard = false)[1]
    @test abs(w - ray) > 1e-3                                       # the unguarded rotation picks up the jump
end end

# The Borel parameter α: a series whose neighbours enter with the same power of k (test/data/pair_borel_series.txt,
# adjacent singularities at 6.078 + 0.262i and 6.428 - 0.167i, on either side of the real ray). With α = 0 the
# neighbours are simple poles of the Borel transform, the approximant places both, and the sum along the ray
# agrees with the Laplace integrals at ±0.5°, inside the sector between them. With α = 1 they are logarithms,
# the approximant misses the lower one, and the sum lands in the sector below it, off by its whole Stokes jump.
@testset "Borel parameter α: neighbours with the same power of k" begin setprecision(BigFloat, 256) do
    progress("Borel parameter α (pair-term series)")
    lines = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "data", "pair_borel_series.txt")))
    a = [complex(parse(BigFloat, split(l)[1]), parse(BigFloat, split(l)[2])) for l in lines]
    e = Expansion(nothing, 0, 0, a)
    k = big"2.0"
    F = [6.078 + 0.262im, 6.428 - 0.167im]
    pade(α) = (b = iszero(α) ? [a[m+1] / factorial(big(m - 1)) for m in 1:length(a)-1] : IntegralResurgence.BorelTransform(a, big(α));
               o = length(b) ÷ 2 - 1; IntegralResurgence.TaylorToPade(b, o, o))
    poles(nd) = IntegralResurgence.Polynomials.roots(IntegralResurgence.Polynomials.Polynomial(nd[2]))
    ray(nd, θ) = a[1] + IntegralResurgence.quadgk(t -> cis(θ) * exp(-k * t * cis(θ)) * IntegralResurgence.PadeEvaluate(nd..., t * cis(θ)),
                                                  big(0), big(Inf); rtol = big"1e-30", order = 40)[1]
    p0, p1 = pade(0), pade(1)
    @test all(f -> minimum(abs.(poles(p0) .- f)) < 0.05, F)        # α = 0 places both neighbours (within 0.031)
    @test minimum(abs.(poles(p1) .- F[2])) > 0.3                    # α = 1 misses the lower one (nearest 0.36)
    v0 = @test_logs (:warn, r"crosses Padé's cut system") match_mode = :any BorelPadeResum(e, k; rtol = big"1e-30", α = 0)[1]
    v1 = @test_logs (:warn, r"crosses Padé's cut system") match_mode = :any BorelPadeResum(e, k; rtol = big"1e-30")[1]
    jump = abs(ray(p0, deg2rad(big(-0.5))) - ray(p0, deg2rad(big(-2.5))))   # Stokes jump across 6.428 - 0.167i
    @test jump > 1e-6 * abs(v0)
    @test abs(v0 - ray(p0, deg2rad(big(0.5)))) < 1e-4 * jump        # α = 0: the sector between the neighbours
    @test abs(v0 - ray(p0, deg2rad(big(-0.5)))) < 1e-4 * jump
    @test abs(v1 - ray(p0, deg2rad(big(-2.5)))) < 2e-2 * jump       # α = 1: the sector below the lower neighbour
    @test BorelPadeResum(e, k; rtol = big"1e-30", α = 1)[1] == v1   # the default is α = 1
end end

@testset "Gauss-Manin system of a complex multiple, f = c g" begin
    # the lifted Bessel exponent x + 1/x (P = 1 + x₁², Q = x₁), with real g and with c = -i
    progress("Gauss-Manin system of a complex multiple")
    @polyvar x₁ x₂ x₃
    g = (1 + x₁^2) * x₂ + x₃ * (x₂ * x₁ - 1)
    c = -im
    GMg, GMf = GaussManin(g), GaussManin(c * g)
    @test GMf.n == GMg.n == 2
    perm = [argmin(abs.(GMf.λs .- c * λ)) for λ in GMg.λs]      # matching critical values
    @test allunique(perm)
    @test maximum(abs, GMf.λs[perm] .- c .* GMg.λs) < 1e-100
    # the residues agree up to the choice of good basis, R → S R S⁻¹: compare their invariants
    @test all(abs(tr(GMf.Rs[perm[j]]^2) - tr(GMg.Rs[j]^2)) < 1e-100 for j in eachindex(perm))
    # the Stokes constants are invariant when the series are rescaled alike, T0 → c^{-1/2} T0
    Σg = ComplexF64.(-im .* GMg.λs)
    T0 = ComplexF64[1, -1im]
    Kg = stokes_constants(Σg, [ComplexF64.(R) for R in GMg.Rs], 0; T0 = T0, method = :matrix)
    Kf = stokes_constants(ComplexF64.(-im .* GMf.λs[perm]), [ComplexF64.(R) for R in GMf.Rs[perm]], 0;
                          T0 = T0 ./ sqrt(complex(c)), method = :matrix)
    @test maximum(abs, Kf - Kg) < 1e-8
    @test round.(Int, abs.(Kg)) == [0 2; 2 0]
    # coefficients that are not real up to a common factor: a clear error instead of an empty system
    @test_throws ErrorException GaussManin(x₁^3 + im * x₁)
end

# Two-variable quartics of type X₉ (x⁴ + a x²y² + y⁴ plus lower-order terms), with nine saddle points.
# Their good bases have coefficients up to 10²⁵, which left the residues badly scaled (‖R‖ ~ 10²⁴)
# and the double-precision transport useless until the residues were balanced (`residue_balance`).
# In the second exponent, critical values far apart (t ≈ 1198i, 74i) and close together (5.5i, 5.3i,
# 3.3i, on the same line) made the keyhole stem, shifted sideways by a large arc, run into a singular
# point until the arcs rejoined the segment itself. Reference: Stokes constants from homotopy
# continuation (HomotopyResurgence.jl, stokesHomotopy(f, [4, 4]; N = 4000), Morse normalisation), K[j, l] = K_jl,
# with the saddle points ordered as Σref.
@testset "Stokes constants of X₉ quartics (nine saddle points)" begin
    progress("Stokes constants of two X₉ quartics")
    @polyvar x y
    X9 = [(x^4 + (1//2)*x^2*y^2 + y^4 - x^2 + (1//3)*y^2 + (1//5)*x*y + (1//7)*x - (1//4)*y + (1//6)*x^3 -
           (1//9)*y^3 + (1//8)*x^2*y + (1//11)*x*y^2,
           ComplexF64[0.014644134553120594 + 0.19015553761276302im, 0.16683307427710475 + 0.5098933768842419im,
                      0.09526933885748153 + 0.016170430654586558im, -0.01464413455312061 + 0.19015553761276302im,
                      -0.16683307427710478 + 0.5098933768842417im, -0.09526933885748153 + 0.01617043065458658im,
                      0.11193446083030655im, 0.47414837076612804im, 0.028660886947170013im],
           [ 0  0 -1  0  0  0 -1  0  0;
             0  0  1  0  0  0  0  1  0;
             1 -1  0  0  0 -1  0  0 -1;
             0  0  0  0  0  1  1  0  0;
             0  0  0  0  0 -1  0 -1  0;
             0  0  1 -1  1  0  0  0 -1;
             1  0  0 -1  0  0  0  0 -1;
             0 -1  0  0  1  0  0  0 -1;
             0  0  1  0  0  1  1  1  0]),
          (x^4 - (3//2)*x^2*y^2 + y^4 - (5//2)*x^2 - (5//4)*y^2 - (11//4)*x - (4//9)*y - (1//3)*x^3 + 2*y^3 +
           2*x^2*y - (4//3)*x*y^2,
           ComplexF64[5.494597519766791im, -0.18585908872806522 - 0.8421835616070656im,
                      0.5262110616437545 - 1.0091886364029803im, 5.256378008122809im,
                      -0.5262110616437546 - 1.0091886364029805im, 0.1858590887280652 - 0.8421835616070655im,
                      1197.5594919674606im, 3.2652855084749612im, 73.65628271355172im],
           [ 0  0 -1 -1  1  0  0  0  0;
             0  0  1 -1  1  1 -1 -1  0;
             1 -1  0  0  0  1  0  0  0;
             1  1  0  0  0  1  1  0  0;
            -1 -1  0  0  0  1  0  0  0;
             0 -1 -1 -1 -1  0  1 -1  0;
             0  1  0 -1  0 -1  0 -1  0;
             0  1  0  0  0  1  1  0  1;
             0  0  0  0  0  0  0 -1  0])]
    for (fX, Σref, Kref) in X9
        GMX = GaussManin(fX)
        tX = transseries(fX, GMX, 0)
        ΣX = ComplexF64[s.f₀ for s in tX]
        RsX = [ComplexF64.(R) for R in GMX.Rs]
        @test maximum(opnorm, RsX) > 1e8                            # the badly scaled good basis
        KX = stokes_constants(ΣX, RsX, 0; T0 = ComplexF64[s.Ts[1] for s in tX], method = :matrix)
        @test maximum(abs, KX - round.(real.(KX))) < 1e-8
        p = [argmin(abs.(Σref .- σ)) for σ in ΣX]
        @test sort(p) == 1:9 && maximum(abs, Σref[p] - ΣX) < 1e-10
        @test round.(Int, real.(KX)) == Kref[p, p]
    end
end

progress("hyperlogarithms and the Stokes constants by every method")
include("hyperlogarithms.jl")

progress("the Stokes update along a path of deformations")
include("southeast_path.jl")

progress("done")
