# The Stokes update with the sign μ of the crossing (stokes_update!, southeast_path): the sign follows
# the direction in which the singulant F_jl = t_l - t_j crosses the positive real axis, the rotation of k
# reproduces the South-East rule (μ = -1 throughout), and the reversed path undoes it.

@testset "Stokes update along a path" begin
    # two singularities, F_12 = t_2 - t_1 = 1 + iy with y running through zero
    K = [0 2; -2 0]
    path(ys; x = 1.0) = [ComplexF64[0, x + im * y] for y in ys]
    down, up = range(1, -1, length = 11), range(-1, 1, length = 11)
    @test southeast_path(path(down), K, [1, 0]) == [1, -2]          # Im F falls: μ = -1
    @test southeast_path(path(up), K, [1, 0]) == [1, 2]             # Im F rises: μ = +1
    @test southeast_path(path(up), K, southeast_path(path(down), K, [1, 0])) == [1, 0]   # round trip
    @test southeast_path(path(down; x = -1.0), K, [1, 0]) == [1, 0] # crossing on the negative axis: none
    # there t_1 crosses the Laplace ray of saddle 2: F_21 = t_1 - t_2 = 1 - iy rises through zero on the
    # positive axis, μ = +1, n_1 += n_2 K[2, 1] = -2
    @test southeast_path(path(down; x = -1.0), K, [0, 1]) == [-2, 1]
    @test stokes_update!([1, 0], K, 1, 2, -1) == [1, -2]
    @test_throws ErrorException stokes_update!([1, 0], K, 1, 2, 0)
    # a third singularity crossing the segment between an adjacent pair: higher-order Stokes phenomenon
    K3 = [0 1 0; -1 0 0; 0 0 0]
    Σs = [ComplexF64[0, 2, 1 + im * y] for y in down]
    @test_logs (:warn, r"higher-order Stokes") southeast_path(Σs, K3, [1, 0, 0])

    # Pearcey integral: rotating k back from θ = π/2 to 0 in the frame of the Laplace ray reproduces the
    # South-East rule, and the reversed rotation returns the Euclidean intersection numbers
    setprecision(BigFloat, 256) do
        @polyvar q
        f = q^4 + 1//2 * q^2 + q
        s7 = sqrt(big(7))
        saddles = [[complex(-big(1)/2)], [(1 - s7 * im)/4], [(1 + s7 * im)/4]]
        GM = GaussManin(f)
        trans = transseries(f, GM, 10; saddles = saddles)
        Σ = ComplexF64[s.f₀ for s in trans]
        T0 = ComplexF64[s.Ts[1] for s in trans]
        KP = round.(Int, real.(stokes_constants(Σ, [ComplexF64.(R) for R in GM.Rs], 0; T0 = T0, method = :matrix)))
        r = relevance(f, Σ, KP, T0; saddles = saddles)
        θs = range(π / 2, 0, length = 400)
        n = southeast_path([cis(θ) .* Σ for θ in θs], KP, r.n0)
        @test n == r.n == southeast(Σ, KP, r.n0)
        @test southeast_path([cis(θ) .* Σ for θ in reverse(θs)], KP, n) == r.n0
    end
end
