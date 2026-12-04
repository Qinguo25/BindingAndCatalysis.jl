module DStable

export judge_dstable, d_class

using SparseArrays
using LinearAlgebra
using JuMP: JuMP
import MathOptInterface as MOI
using Arpack: Arpack
using Clarabel: Clarabel

@inline tri_index(i::Int, j::Int) = (j * (j - 1)) ÷ 2 + i  # 要求 i <= j

function _default_optimizer_factory(time_limit::Real)
    return JuMP.optimizer_with_attributes(
        Clarabel.Optimizer, "verbose" => false, "time_limit" => Float64(time_limit)
    )
end

function _build_model(optimizer_factory)
    model = JuMP.Model(optimizer_factory)
    try
        set_silent(model)
    catch
        # 某些优化器不支持 MOI.Silent()，忽略即可
    end
    return model
end

"""
    _obvious_not_hurwitz(A; ...)

单边测试：

  - 返回 `true`     : 已证实 A 不是 Hurwitz
  - 返回 `missing`  : 无法确定
"""
function _obvious_not_hurwitz(
    A::SparseMatrixCSC{Float64, Int};
    dense_exact_threshold::Int=256,
    spectral_tol::Float64=1e-8,
    eigs_tol::Float64=1e-8,
    eigs_maxiter::Int=2000,
)
    n = size(A, 1)

    # 小规模：直接精确（数值上）算全部特征值
    if n <= dense_exact_threshold
        α = maximum(real.(eigvals(Matrix(A))))
        return α > spectral_tol ? true : missing
    end

    # 大规模：ARPACK 做单边筛查
    # 若 Ritz 对满足 Re(λ̂) - residual > 0，则可保守判定存在 RHP 特征值
    try
        λ, V, nconv, _, _, _ = Arpack.eigs(
            A;
            nev=1,
            which=:LR,      # largest real part
            tol=eigs_tol,
            maxiter=eigs_maxiter,
            ritzvec=true,
        )
        if nconv >= 1
            λ1 = λ[1]
            v1 = V[:, 1]
            r = norm(A * v1 - λ1 * v1) / max(norm(v1), eps(Float64))
            if real(λ1) - r > spectral_tol
                return true
            end
        end
    catch
        # 留给后续 SDP
    end

    return missing
end

"""
构造 -(A'P + P*A) - tI 的上三角向量化，
其中 P = diag(signs .* x).
如果 signs === nothing，则表示全正号。
"""
function _neg_lyap_triangle(
    A::SparseMatrixCSC{Float64, Int},
    x,
    t;
    signs::Union{Nothing, AbstractVector{<:Real}}=nothing,
)
    n = size(A, 1)
    tri = [JuMP.AffExpr(0.0) for _ in 1:(n * (n + 1) ÷ 2)]

    # 对角：-t I
    for i in 1:n
        JuMP.add_to_expression!(tri[tri_index(i, i)], -1.0, t)
    end

    rows = rowvals(A)
    vals = nonzeros(A)

    # 对每个非零 a_{row,col}：
    # 上三角位置 (min(row,col), max(row,col))
    # 接收 a_{row,col} * p_row 的贡献；对角项会自动翻倍
    for col in 1:n
        for ptr in nzrange(A, col)
            row = rows[ptr]
            a = vals[ptr]

            i = min(row, col)
            j = max(row, col)
            idx = tri_index(i, j)

            s = isnothing(signs) ? 1.0 : Float64(signs[row])
            coeff = -(row == col ? 2.0 : 1.0) * a * s
            JuMP.add_to_expression!(tri[idx], coeff, x[row])
        end
    end

    return tri
end

# Check each strict Lyapunov inequality using exact Schur complements.
# Only the upper triangle is used. Every pivot must be strictly positive.
function _exact_diagonal_witness(U, vertices, p)
    all(>(0), p) || return false
    for rows in vertices
        PQ = Diagonal(p) * U[collect(rows), :]
        S = -(PQ + transpose(PQ))
        n = size(S, 1)
        for i in 1:n
            S[i, i] > 0 || return false
            for j in (i + 1):n
                factor = S[i, j] / S[i, i]
                for k in j:n
                    S[j, k] -= factor * S[i, k]
                end
            end
        end
    end
    return true
end

"""
Seek one positive diagonal P with Q'P + P*Q strictly negative definite for
every independent choice of row Q[i,:] from U[supports[i],:]. This inequality
then holds throughout their convex hull. A false result gives no certificate.
"""
function _common_diagonal_certificate(
    U::AbstractMatrix{<:Union{Integer,Rational}}, supports, max_vertices::Integer,
)
    n = size(U, 2)
    length(supports) == n || throw(DimensionMismatch("Expected one support per balance."))
    n == 0 && return true
    choices = [unique(j -> Tuple(@view U[j, :]), support) for support in supports]
    budget = max_vertices
    for (i, rows) in enumerate(choices)
        1 <= length(rows) <= budget || return false
        budget = div(budget, length(rows))
        # Strict definiteness requires a negative diagonal entry at every vertex.
        all(j -> U[j, i] < 0, rows) || return false
    end

    exact = Rational{BigInt}.(U)
    vertices = Iterators.product(choices...)
    _exact_diagonal_witness(exact, vertices, ones(Int, n)) && return true

    model = _build_model(_default_optimizer_factory(20.0))
    # Only the primal diagonal is needed for the exact check.
    JuMP.set_optimizer_attribute(model, "chordal_decomposition_complete_dual", false)
    JuMP.@variable(model, p[1:n] >= 0)
    JuMP.@variable(model, t >= 0)
    JuMP.@constraint(model, sum(p) == 1)
    for rows in vertices
        Q = exact[collect(rows), :]
        # A positive scale per vertex preserves the set of common witnesses.
        A = sparse(Float64.(Q ./ maximum(abs, Q)))
        tri = _neg_lyap_triangle(A, p, t)
        JuMP.@constraint(model, tri in MOI.PositiveSemidefiniteConeTriangle(n))
    end
    JuMP.@objective(model, Max, t)
    JuMP.optimize!(model)
    JuMP.has_values(model) || return false
    witness = JuMP.value.(p)
    all(isfinite, witness) || return false
    return _exact_diagonal_witness(exact, vertices, Rational{BigInt}.(witness))
end

"""
求解
max t
s.t. -(A'P + P*A) - tI ⪰ 0,
P = diag(signs .* x),
x_i >= p_floor,
sum(x) = 1.
返回最优 t；若求解失败则返回 -Inf。
"""
function _signed_diag_lyap_margin(
    A::SparseMatrixCSC{Float64, Int};
    optimizer_factory,
    p_floor::Float64=1e-8,
    signs::Union{Nothing, AbstractVector{<:Real}}=nothing,
)
    n = size(A, 1)
    n * p_floor < 1 || throw(ArgumentError("需要满足 n * p_floor < 1"))

    model = _build_model(optimizer_factory)

    JuMP.@variable(model, x[1:n] >= p_floor)
    JuMP.@variable(model, t >= 0.0)
    JuMP.@constraint(model, sum(x) == 1.0)

    tri = _neg_lyap_triangle(A, x, t; signs=signs)
    JuMP.@constraint(model, tri in MOI.PositiveSemidefiniteConeTriangle(n))
    JuMP.@objective(model, Max, t)

    JuMP.optimize!(model)

    st = JuMP.termination_status(model)
    if st == MOI.OPTIMAL || st == MOI.ALMOST_OPTIMAL
        return JuMP.value(t)
    end
    return -Inf
end

"""
判据 B 的可选备份：
只枚举“恰好一个负号”的模式。
找到即可给出强 0 证书。
"""
function _strong_zero_certificate_singletons(
    A::SparseMatrixCSC{Float64, Int};
    optimizer_factory,
    p_floor::Float64=1e-8,
    margin_tol::Float64=1e-7,
    max_patterns::Int=16,
)
    n = size(A, 1)
    n == 0 && return false
    max_patterns <= 0 && return false

    # 启发式：先试对角元较大的位置
    ord = sortperm(diag(A); rev=true)
    kmax = min(n, max_patterns)

    for kk in 1:kmax
        k = ord[kk]
        signs = ones(Float64, n)
        signs[k] = -1.0

        t = _signed_diag_lyap_margin(
            A; optimizer_factory=optimizer_factory, p_floor=p_floor, signs=signs
        )
        if isfinite(t) && t > margin_tol
            return true
        end
    end

    return false
end

"""
    judge_dstable(A; kwargs...) -> Union{Bool, Missing}

输出 `true` 表示已证实 D-stable，`false` 表示已证实不 D-stable，
`missing` 表示当前判据无法判断。
`false` 不表示每个正对角缩放都不稳定；某些缩放仍可能是 Hurwitz。

默认是“性能优先”：

 1. 先做单边的非 Hurwitz 筛查；
 2. 再做 diagonal stability SDP；
 3. 默认不跑判据 B 的符号枚举；
    若要启用，把 try_strong_zero=true。
"""
function judge_dstable(
    Ain::AbstractMatrix{<:Real};
    # optimizer_factory = nothing,
    time_limit::Float64=20.0,
    dense_exact_threshold::Int=256,
    spectral_tol::Float64=1e-8,
    eigs_tol::Float64=1e-8,
    eigs_maxiter::Int=2000,
    p_floor::Float64=1e-8,
    margin_tol::Float64=1e-7,
    try_strong_zero::Bool=false,
    strong_zero_patterns::Int=16,
)
    n, m = size(Ain)
    n == m || throw(ArgumentError("A 必须是方阵"))

    if n == 0
        return true
    end

    A = sparse(Float64.(Ain))
    all(isfinite, nonzeros(A)) || throw(ArgumentError("A 含 NaN/Inf"))

    # 归一化，改善数值条件；不改变稳定性符号
    scale = max(opnorm(A, Inf), 1.0)
    A = A / scale

    # if optimizer_factory === nothing
    optimizer_factory = _default_optimizer_factory(time_limit)
    # end

    # Step 0: 便宜的单边 0 证书
    rhp = _obvious_not_hurwitz(
        A;
        dense_exact_threshold=dense_exact_threshold,
        spectral_tol=spectral_tol,
        eigs_tol=eigs_tol,
        eigs_maxiter=eigs_maxiter,
    )
    if rhp === true
        return false
    end

    # Step 0.1: for lesser than 3 dim matrix, we know explicitly the d-stable conditon

    if n <= 3
        return d_class(Matrix(A); tol=margin_tol)
    end

    # Step 1: diagonal stability => D-stable
    tpos = _signed_diag_lyap_margin(
        A; optimizer_factory=optimizer_factory, p_floor=p_floor, signs=nothing
    )
    if isfinite(tpos) && tpos > margin_tol
        return true
    end

    # Step 2: 可选的强 0 证书备份（只在谱筛查未明确时有意义）
    if try_strong_zero && ismissing(rhp)
        if _strong_zero_certificate_singletons(
            A;
            optimizer_factory=optimizer_factory,
            p_floor=p_floor,
            margin_tol=margin_tol,
            max_patterns=strong_zero_patterns,
        )
            return false
        end
    end

    return missing
end

"""
    d_class(A; tol=1e-10)

For real square matrices A with size n = 1, 2, or 3:

Return `true` when D-stability is certified, `false` when failure of D-stability
is certified, and `missing` when the input lies inside a numerical tolerance
band or the implemented criteria do not obtain a certificate. The negative
branches can establish the stronger property that no positive diagonal scaling
is Hurwitz; other non-D-stable cases may remain unclassified by this helper.

Definition:
D-stable:      D*A is Hurwitz for every positive diagonal D.
Not D-stable:  there exists a positive diagonal D for which D*A is not Hurwitz.
The second statement does not imply that every positive diagonal scaling is
non-Hurwitz.
"""
function d_class(A::AbstractMatrix; tol::Real=1e-10)
    n, m = size(A)
    n == m || throw(ArgumentError("A must be square."))
    1 <= n <= 3 || throw(ArgumentError("Only n = 1, 2, 3 are supported."))

    all(isreal, A) || throw(ArgumentError("A must be real."))

    B = Float64.(real.(A))

    pos(x) = x > tol
    neg(x) = x < -tol
    nonpos(x) = x <= 0
    nonneg(x) = x >= 0

    # ---------- n = 1 ----------
    if n == 1
        a = B[1, 1]

        neg(a) && return true     # always Hurwitz after positive scaling
        pos(a) && return false    # never Hurwitz after positive scaling
        return missing
    end

    # ---------- n = 2 ----------
    if n == 2
        a = B[1, 1]
        d = B[2, 2]
        detA = B[1, 1] * B[2, 2] - B[1, 2] * B[2, 1]

        # D-stable iff det(A)>0, a<=0, d<=0, and not both a,d are zero.
        if pos(detA) && nonpos(a) && nonpos(d) && neg(a + d)
            return true
        end

        # Certify D-instability only outside the determinant/trace tolerance bands.
        if neg(detA) || (nonneg(a) && nonneg(d) && pos(a + d))
            return false
        end

        return missing
    end

    # ---------- n = 3 ----------
    a11, a12, a13 = B[1, 1], B[1, 2], B[1, 3]
    a21, a22, a23 = B[2, 1], B[2, 2], B[2, 3]
    a31, a32, a33 = B[3, 1], B[3, 2], B[3, 3]

    # alpha_i = -a_ii
    alpha = [-a11, -a22, -a33]

    # Principal 2x2 minors
    Δ12 = a11 * a22 - a12 * a21
    Δ13 = a11 * a33 - a13 * a31
    Δ23 = a22 * a33 - a23 * a32

    # beta is ordered so that
    # p2/(xyz) = beta[1]/x + beta[2]/y + beta[3]/z
    beta = [Δ23, Δ13, Δ12]

    delta = -det(B)

    # ---------- Check D-stability for n = 3 ----------
    #
    # Need:
    #   alpha_i >= 0, not all zero
    #   beta_i  >= 0, not all zero
    #   delta > 0
    #   inf_x (alpha⋅x)(beta⋅1/x) > delta
    #
    # The infimum is:
    #   (sum_i sqrt(alpha_i * beta_i))^2
    #
    alpha_ok = all(nonneg, alpha) && any(x -> x > 0, alpha)
    beta_ok = all(nonneg, beta) && any(x -> x > 0, beta)

    if pos(delta) && alpha_ok && beta_ok
        lower = sum(sqrt(max(alpha[i], 0.0) * max(beta[i], 0.0)) for i in 1:3)^2

        if lower - delta > tol
            return true
        end
    end

    # ---------- Check D-stabilizability for n = 3 ----------
    #
    # A is D-unstable iff it is NOT possible to find a positive diagonal D
    # such that D*A is Hurwitz.
    #
    # For n=3 this reduces to checking whether
    #
    #   sup_{x>0, alpha⋅x>0} (alpha⋅x)(beta⋅1/x) > delta.
    #
    function d_stabilizable_3(alpha, beta, delta)
        if !pos(delta)
            neg(delta) && return false
            return missing
        end

        any(x -> abs(x) <= tol, alpha) && return missing
        any(x -> abs(x) <= tol, beta) && return missing

        P = findall(i -> alpha[i] > 0, 1:3)

        # Need alpha⋅x > 0 for some positive x.
        isempty(P) && return false

        # Need beta⋅1/x positive somewhere.
        any(i -> beta[i] > 0, 1:3) || return false

        # If at least two alpha_i are positive and some beta_j is positive,
        # the supremum is +∞.
        if length(P) >= 2
            return true
        end

        # Exactly one positive alpha.
        k = P[1]

        # If some beta_j > 0 with j != k, again the supremum is +∞.
        for j in 1:3
            if j != k && beta[j] > 0
                return true
            end
        end

        # Now the only possible positive beta is beta[k].
        beta[k] > 0 || return false

        C = alpha[k] * beta[k]

        S = 0.0
        for j in 1:3
            j == k && continue

            if alpha[j] < 0 && beta[j] < 0
                S += sqrt((-alpha[j]) * (-beta[j]) / C)
            end
        end

        M = C * max(1.0 - S, 0.0)^2

        M > delta + tol && return true
        M < delta - tol && return false
        return missing
    end

    stabilizable = d_stabilizable_3(alpha, beta, delta)
    return stabilizable === false ? false : missing
end

end # module DStable
