##### BdG correlations of a lattice with neither inversion nor time reversal, T(k) != T(-k). Up to v3.4.0 GetGk! built G and F
##### at k from the negative-energy states at k and particle-hole partners assumed at the same k, which holds only when
##### T(k) = T(-k). The references here are independent of that: the normal-state Model, and the -k diagonalization.

@testset "BdG correlations with T(k) != T(-k)" begin
    S       =   SpinMats(1 // 2)
    σ0, σx, σy  =   ComplexF64.(S[4]), ComplexF64.(2 .* S[1]), ComplexF64.(2 .* S[2])
    T, mu   =   0.1, 0.2

    function hopping_cell()
        uc  =   UnitCell([[1.0, 0.0], [0.0, 1.0]], 2, 2)
        AddBasisSite!(uc, [0.0, 0.0])
        tx  =   Param(1.0, 2)
        AddAnisotropicBond!(tx, uc, 1, 1, [1, 0], -exp(0.7im) .* σ0 .+ 0.3im .* σy, 1.0, "tx")     ##### complex: ε(k) != ε(-k)
        ty  =   Param(1.0, 2)
        AddAnisotropicBond!(ty, uc, 1, 1, [0, 1], -0.6 .* σ0 .+ 0.2 .* σx, 1.0, "ty")
        CreateUnitCell!(uc, [tx, ty])
        return uc
    end

    function pairing_cell(Δs, Δp)
        uc  =   UnitCell([[1.0, 0.0], [0.0, 1.0]], 2, 2)
        AddBasisSite!(uc, [0.0, 0.0])
        iszero(Δs) && iszero(Δp) && return uc
        s   =   Param(Δs, 2)
        AddAnisotropicBond!(s, uc, 1, 1, [0, 0], ComplexF64[0 1; -1 0], 0.0, "on-site singlet")
        p   =   Param(Δp, 2)
        AddAnisotropicBond!(p, uc, 1, 1, [1, 0], σ0, 1.0, "x triplet")
        CreateUnitCell!(uc, [s, p])
        return uc
    end

    function bdg_model(Δs, Δp)
        hop =   hopping_cell()
        bz  =   BZ([12, 12])
        FillBZ!(bz, hop)
        H   =   Hamiltonian(hop, pairing_cell(Δs, Δp), bz)
        DiagonalizeHamiltonian!(H ; verbose = false)
        M   =   BdGModel(hop, pairing_cell(Δs, Δp), bz, H ; T = T, mu = mu)
        SolveModel!(M ; verbose = false)
        return M
    end

    ##### index of -k on the grid
    function minus_k(bz, uc)
        frac    =   [[dot(k, a) / (2 * pi) for a in uc.primitives] for k in vec(bz.ks)]
        J       =   [findfirst(g -> all(x -> abs(x - round(x)) < 1e-9, g .+ f), frac) for f in frac]
        @test !any(isnothing, J)
        return J
    end

    @testset "normal state equals Model" begin
        hop =   hopping_cell()
        bz  =   BZ([12, 12])
        FillBZ!(bz, hop)
        Hn  =   Hamiltonian(hop, bz)
        DiagonalizeHamiltonian!(Hn ; verbose = false)
        Mn  =   Model(hop, bz, Hn ; T = T, mu = mu)
        SolveModel!(Mn ; verbose = false)

        M   =   bdg_model(0.0, 0.0)
        @test maximum(norm(Ek - reverse(-Ek)) for Ek in M.Ham.bands) > 1e-2      ##### spectrum at k not ± symmetric
        @test maximum(norm.(vec(M.Gk) .- vec(Mn.Gk))) < 1e-10
        @test maximum(norm.(M.Fk)) < 1e-12
        @test M.filling ≈ Mn.filling atol = 1e-12
    end

    @testset "with pairing" begin
        M   =   bdg_model(0.3, 0.2)
        N   =   size(M.Gk[begin], 1)
        J   =   minus_k(M.bz, M.uc_hop)
        Gk, Fk  =   vec(M.Gk), vec(M.Fk)
        states, bands   =   vec(M.Ham.states), vec(M.Ham.bands)
        @test maximum(norm(Ek - reverse(-Ek)) for Ek in bands) > 1e-2
        for n in eachindex(Gk)
            @test Gk[n] ≈ Gk[n]' atol = 1e-12
            @test Fk[n] ≈ -transpose(Fk[J[n]]) atol = 1e-12                    ##### <c†_k c†_-k> = -<c†_-k c†_k>ᵀ
            V   =   states[J[n]]                                                ##### Ψ_-k = (c_-k, c†_k) = V γ_-k
            f   =   DistFunction(bands[J[n]] ; T = T, mu = 0.0)
            CC  =   (conj.(V[N+1:2N, :]) .* transpose(f)) * transpose(V[N+1:2N, :])   ##### <c_k c†_k> from -k
            @test CC ≈ I - transpose(Gk[n]) atol = 1e-12
        end
        @test FindFilling(M) ≈ real(sum(tr, Gk)) / (length(Gk) * N) atol = 1e-12
    end
end
