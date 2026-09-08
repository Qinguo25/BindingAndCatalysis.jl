include("criterion.jl")
using LinearAlgebra
using StatsBase

n4 = 4
n5 = 5
e4 = [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)]
e5 = [(1,2),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5),(3,4),(3,5),(4,5)]
row4 = [[1,5,6,7],[2,5,8,9],[3,6,8,10],[4,7,9,10]]
row5 = [[1,6,7,8,9],[2,6,10,11,12],[3,7,10,13,14],[4,8,11,13,15],[5,9,12,14,15]]

# subnetwork K: L12,L13,L14,L23,L24,L34 (positions 1,2,3,5,6,8 of e5)
lk = [0.0, 1.0, 2.0, 8.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0]
lk4 = [lk[1], lk[2], lk[3], lk[5], lk[6], lk[8]]
println("lk4 = ", lk4)

s4to5 = Dict{Int,Int}(1=>1,2=>2,3=>3,4=>4, 5=>6, 6=>7, 7=>8, 8=>10, 9=>11, 10=>13)

configs4 = [[f1,f2,f3,f4] for f1 in row4[1], f2 in row4[2], f3 in row4[3], f4 in row4[4]]
pres4 = [f for f in configs4 if fulldim(f, n4, lk4)]
println("n=4 complex size: ", length(pres4))

# extensions: redirect each subset of rows to D_{j5}, row5 choice in {5,9,12,14,15}
col_j5(j) = 5 + findfirst(e -> e == (min(j,5), max(j,5)), e5)
total_ext = 0
dr_redirects = 0
for g in pres4
    D = [j for j in 1:4 if g[j] != j]            # dimer rows of g
    for Rmask in 0:(2^4 - 1)
        R = [j for j in 1:4 if (Rmask >> (j-1)) & 1 == 1]
        # R must be a subset of monomer rows? allow all, then filter by presence
        f = zeros(Int, 5)
        for j in 1:4
            f[j] = (j in R) ? col_j5(j) : s4to5[g[j]]
        end
        for c in [5, 9, 12, 14, 15]
            f[5] = c
            if fulldim(f, n5, lk)
                global total_ext += 1
                if any(j -> j in D, R)
                    global dr_redirects += 1
                    println("DIMER-ROW REDIRECT: g=", g, "  R=", R, "  c=", c, "  f=", copy(f))
                end
            end
        end
    end
end
println("total present extensions: ", total_ext)
println("dimer-row redirects: ", dr_redirects)
