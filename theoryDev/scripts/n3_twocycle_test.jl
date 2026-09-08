include("criterion.jl")
using LinearAlgebra, Random
Random.seed!(3)

function generic_lk(order)
    lk = zeros(Float64, length(order))
    for (k, pos) in enumerate(order)
        lk[pos] = (k - 1) + rand()
    end
    return lk
end

function twocycles_negative(f, n, logK)
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    w = Dict{Tuple{Int,Int},Float64}()
    function add!(a, b, ww)
        w[(a,b)] = max(get(w, (a,b), -Inf), ww)
    end
    for i in 1:n
        if f[i] == i
            for j in 1:n
                j == i && continue
                pos = findfirst(e -> e == (min(i,j), max(i,j)), edge_list)
                add!(j, 0, logK[pos])
            end
        else
            e = edge_list[f[i] - n]
            j = e[1] == i ? e[2] : e[1]
            pos_ij = findfirst(ed -> ed == (min(i,j), max(i,j)), edge_list)
            add!(0, j, -logK[pos_ij])
            for k in 1:n
                (k == i || k == j) && continue
                pos_ik = findfirst(ed -> ed == (min(i,k), max(i,k)), edge_list)
                add!(k, j, logK[pos_ik] - logK[pos_ij])
            end
        end
    end
    for (a, b) in collect(keys(w))
        a == b && continue
        if haskey(w, (b, a)) && w[(a,b)] + w[(b,a)] >= -1e-9
            return false
        end
    end
    return true
end

n = 3
row3 = [[1,4,5],[2,4,6],[3,5,6]]
configs3 = [[f1,f2,f3] for f1 in row3[1], f2 in row3[2], f3 in row3[3]]
mism = 0
for rep in 1:6
    lk = generic_lk([1,2,3])
    for f in configs3
        fd = fulldim(f, n, lk)
        t2 = twocycles_negative(f, n, lk)
        if fd != t2
            global mism += 1
            println("mismatch: f=", f, " full=", fd, " 2c=", t2, " lk=", lk)
        end
    end
end
println("n=3 mismatches (2-cycle criterion vs full): ", mism)
