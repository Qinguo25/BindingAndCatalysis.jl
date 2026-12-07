# __precompile__(false)
module BindingAndCatalysis

#========================================================================================#
# Dependencies
#========================================================================================#

using LinearAlgebra
using Symbolics

import HomotopyContinuation as HC
import DiffEqCallbacks as CB
import OrdinaryDiffEq as ODE
using OrdinaryDiffEq: AutoForwardDiff, ODESolution

using Distributions: Normal
using Graphs
using Polyhedra
using ProgressMeter
using SparseArrays
using Statistics: mean, median!, quantile

import Base: summary, show
using CDDLib: CDDLib
using JSON3: JSON3
using Printf: Printf
using Random: Random

# Latex rendering is used by symbolic display helpers.
using Latexify

#========================================================================================#
# Internal paths and exact numeric types
#========================================================================================#

const _SRC_DIR = @__DIR__
const _MATHCORE_DIR = joinpath(_SRC_DIR, "Mathcore")

_include_src(path...) = include(joinpath(_SRC_DIR, path...))
_include_mathcore(path...) = include(joinpath(_MATHCORE_DIR, path...))

# Exact log rational types
_include_src("ExactTypes.jl")
using .ExactTypes: ExactLogExpr, exact_log10, exact_log10_ratio

#========================================================================================#
# Public API exports
#========================================================================================#

export Bnc, update_catalysis!, finite_steady_states
export ExactLogExpr, exact_log10, exact_log10_ratio

# Polyhedra backend exports
export Polyhedron, HRep, MixedMatHRep, hrep, polyhedron
export VRep, vrep, points, rays
export HalfSpace, HyperPlane, intersect, eliminate, detecthlinearity!, removehredundancy!
export dim, fulldim, hashyperplanes, hyperplanes, allhalfspaces, issubset
export get_Lcat

#========================================================================================#
# Core shared types
#========================================================================================#

_include_src("volume_calc.jl")
_include_src("RTypes.jl")

#========================================================================================#
# Numerical integration cache
#========================================================================================#

"""
    IntegrationHelper

Container for cached integration starting points and sparse matrix index helpers.
Used for Integration during homotopy continuation.
"""
mutable struct IntegrationHelper
    _anchor_log_x::Vector{<:Real}
    _anchor_log_qK::Vector{<:Real}

    _LN_top_idx::Vector{Int} # first d row index of _LN_sparse
    _LN_top_rows::Vector{Int} # the corresponding row number in L for _LN_top_idx
    _LN_top_cols::Vector{Int} # the corresponding column number in L for _LN_top_idx

    _LN_bottom_idx::Vector{Int} # last r row index of _LN_sparse
    _LN_bottom_rows::Vector{Int} # the corresponding row number in N for _LN_bottom_idx
    _LN_bottom_cols::Vector{Int} # the corresponding column number in N for _LN_bottom_idx
    _LN_top_diag_idx::Vector{Int} # one perturbation nzval index per top row, chosen to preserve nonsingularity

    _LN_sparse::SparseMatrixCSC{Float64, Int} # cached Float64.(sparse([L; N])) for numerical integration
    _LN_lu::Union{SparseArrays.UMFPACK.UmfpackLU{Float64, Int}, Nothing} # LU decomposition of _LNt_sparse, used for fast calculation
end

@inline function calc_integration_helper(L, N)
    n = size(L, 2)
    d = size(L, 1)
    r = size(N, 1)
    _anchor_log_x = zeros(n)
    _anchor_log_qK = vcat(vec(log10.(sum(L; dims=2))), zeros(r))

    _LN_sparse = Float64.(sparse([L; N]))
    (_LN_top_rows, _LN_top_cols, _LN_top_idx) = rowmask_indices(_LN_sparse, 1, d)
    (_LN_bottom_rows, _LN_bottom_cols, _LN_bottom_idx) = rowmask_indices(
        _LN_sparse, d + 1, n
    )
    _LN_top_diag_idx = diag_indices(_LN_sparse, d)

    _LN_lu = rank(_LN_sparse) == n ? lu(_LN_sparse) : nothing

    return IntegrationHelper(
        _anchor_log_x,
        _anchor_log_qK,
        _LN_top_idx,
        _LN_top_rows,
        _LN_top_cols,
        _LN_bottom_idx,
        _LN_bottom_rows,
        _LN_bottom_cols,
        _LN_top_diag_idx,
        _LN_sparse,
        _LN_lu,
    )
end

#========================================================================================#
# Abstract interfaces
#========================================================================================#

abstract type AbstractBnc end
abstract type AbstractRegime end
abstract type AbstractHyperPlane end
abstract type AbstractHelper end

#========================================================================================#
# f(L) -> {P, P0, C, C0} helpers
#========================================================================================#

_include_src("utils", "HyperPlanes.jl")

#========================================================================================#
# Regime containers
#========================================================================================#

struct Regimes{T, R <: AbstractRegime, A <: AbstractArray{R}}
    regimes_perm_dict::Dict{Tuple{Vararg{T}}, Int}
    regimes_data::A
end

function Base.getproperty(rgms::Regimes, name::Symbol)
    if name === :vertices_perm_dict
        return getfield(rgms, :regimes_perm_dict)
    elseif name === :vertices_data
        return getfield(rgms, :regimes_data)
    end
    return getfield(rgms, name)
end

function Base.propertynames(::Regimes, private::Bool=false)
    names = (:regimes_perm_dict, :regimes_data)
    return private ? (names..., :vertices_perm_dict, :vertices_data) : names
end

const BindAffineMatrix = Union{
    SparseMatrixCSC{Float64, Int},  # Keep this for now as singular regimes's C
    SparseMatrixCSC{Rational{Int}, Int},
}
const BindConditionBiasVector = Union{Vector{Float64}, Vector{ExactLogExpr}}

#========================================================================================#
# Binding regimes
#========================================================================================#

"""
    BindRegime

Representation of a binding regime in a binding network, including cached
linear maps and polyhedral conditions.
"""
mutable struct BindRegime{F, T} <: AbstractRegime
    #--- Parent Bnc model reference ---
    network::Union{AbstractBnc, Nothing} # Reference to the parent Bnc model

    # --- Initial / Identifying Properties ---
    perm::Vector{T} # The regime vector
    idx::Int # Index of the regime in the parent Regimes container
    is_asymptotic::Bool # Whether the regime is asymptotic or not.

    # --- Basic Properties ---
    P::Union{SparseMatrixCSC{Int, Int}, Nothing}
    P0::Union{Vector{F}, Nothing}
    M::Union{SparseMatrixCSC{Int, Int}, Nothing}
    M0::Union{Vector{F}, Nothing}
    C_x::Union{SparseMatrixCSC{Int, Int}, Nothing}
    C0_x::Union{Vector{F}, Nothing}

    # --- Expensive Calculated Properties ---
    nullity::T
    H::Union{BindAffineMatrix, Nothing}
    H0::Union{Vector{F}, Nothing}
    C_qK::Union{BindAffineMatrix, Nothing}
    C0_qK::Union{BindConditionBiasVector, Nothing}

    volume::Union{Volume, Nothing}

    function BindRegime(;
        network=nothing, perm, idx, is_asymptotic, nullity::T
    ) where {T <: Integer}
        return new{ExactLogExpr, T}(
            network,
            perm,
            idx,
            is_asymptotic,
            nothing,
            nothing,
            nothing,
            nothing,
            nothing,
            nothing, # P, P0, M, M0, C_x, C0_x
            nullity,
            nothing,
            nothing, # H, H0
            nothing,
            nothing, # C_qK,C0_qK
            nothing,
        )
    end
end

#========================================================================================#
# Catalytic steady states
#========================================================================================#

"""
    SteadyStateCatalysis

Catalytic steady-state definition in the original binding coordinates. Columns
of `Γ` and rows of `Π` refer to `active_fluxes` in the input reaction order.
The matrix `conservation_matrix` maps the original binding totals to `w`,
and `w_matrix = conservation_matrix * bn.L` maps species to the same totals.
"""
struct SteadyStateCatalysis{M<:AbstractBnc} <: AbstractBnc
    bn::M
    active_fluxes::Vector{Int}
    balance_rows::Vector{Int}
    Γ::SparseMatrixCSC{Int,Int}
    Π::SparseMatrixCSC{Int,Int}
    F::SparseMatrixCSC{Rational{Int},Int}
    F0::Vector{ExactLogExpr}
    conservation_matrix::SparseMatrixCSC{Int,Int}
    w_matrix::SparseMatrixCSC{Int,Int}
    w_sym::Vector{Num}
    k_sym::Vector{Num}
    v_sym::Vector{Num}
end

"""A simultaneous dominance choice for the conserved totals and active flux balances."""
struct SteadyStateRegime <: AbstractRegime
    network::SteadyStateCatalysis
    idx::Int
    w_perm::Vector{Int}
    flux_pos::Vector{Int}
    flux_neg::Vector{Int}
    C_xk::SparseMatrixCSC{Rational{Int}, Int}
    C0_xk::Vector{ExactLogExpr}
    # The full rectangular relation is A log(x) = B log(w,K,k) - offset.
    A::SparseMatrixCSC{Rational{Int}, Int}
    B::SparseMatrixCSC{Rational{Int}, Int}
    offset::Vector{ExactLogExpr}
    independent_rows::Vector{Int}
end

#========================================================================================#
# Binding network model
#========================================================================================#

"""
    Bnc

Binding network model with stoichiometry, conservation laws, and derived
structures for regime analysis.
"""
mutable struct Bnc{T} <: AbstractBnc # T is the int type used for regime indices.
    # Binding network matrices
    N::SparseMatrixCSC{Int, Int} # binding reaction matrix
    L::SparseMatrixCSC{Int, Int} # conservation law matrix

    r::Int # number of reactions
    n::Int # number of variables
    d::Int # number of conserved quantities
    # lcm::Int # least common multiple of [L;N]^{-1}

    # Symbol metadata
    x_sym::Vector{Num} # species symbols, each column is a species
    q_sym::Vector{Num}
    K_sym::Vector{Num}

    # Catalysis network data
    catalysis::Union{Nothing, SteadyStateCatalysis{Bnc{T}}}

    # Cached regime data
    BindRegimes::Union{Regimes, Nothing}
    steady_state_regimes::Union{Nothing, Vector{SteadyStateRegime}}

    # Graph and affine propagation caches
    vertices_graph::Union{Any, Nothing} # legacy field name for the regime graph
    _vertices_Nρ_inv_dict::Union{Any, Nothing} # legacy field name for regime affine caches
    _regimes_affine_ready::Bool
    _regimes_affine_lock::ReentrantLock
    _integration_helper_lock::ReentrantLock
    _definition_revision::UInt64 # Changes to the model definition invalidate analysis contexts.

    # Numeric helpers
    direction::Int8 # direction of the binding reactions, determine the ray direction for invertible regime, calculated by sign of det[L;N]
    IntegrationHelper::Union{IntegrationHelper, Nothing}
    _L_helper::AbstractHelper # MatrixHelper

    # Inner constructor
    function Bnc{T}(N, L, x_sym, q_sym, K_sym) where {T <: Integer}
        N_sparse = sparse(N)
        L_sparse = sparse(L)
        N_dense = Matrix{Int}(N)
        L_dense = Matrix{Int}(L)

        # get desired values
        r, n = size(N_dense)
        d, n_L = size(L_dense)
        # Validate dimensions for binding network, check if its legal.
        let
            @assert n == d + r "d+r is not equal to n"
            @assert n_L == n "L must have the same number of columns as N"
            @assert length(x_sym) == n "x_sym length must equal number of species (n)"
            @assert length(q_sym) == d "q_sym length must equal number of conserved quantities (d)"
            @assert length(K_sym) == r "K_sym length must equal number of reactions (r)"
        end

        # Direction of the binding reactions.
        M = vcat(L_dense, N_dense)
        direction = _det_sign_exact(M)

        _L_helper = _build_matrix_helper(L)
        return new(
            N_sparse,
            L_sparse,
            r,
            n,
            d,
            x_sym,
            q_sym,
            K_sym,
            nothing,                         # catalysis
            nothing,                         # BindRegimes
            nothing,                         # steady_state_regimes
            nothing,                         # vertices_graph, legacy field name
            nothing,                         # _vertices_Nρ_inv_dict, legacy field name
            false,                           # _regimes_affine_ready
            ReentrantLock(),                 # _regimes_affine_lock
            ReentrantLock(),                 # _integration_helper_lock
            UInt64(0),                      # _definition_revision
            direction,
            nothing,
            _L_helper,
        )
    end
end
#========================================================================================#
# Source loading
#========================================================================================#

_include_src("steady_state_catalysis.jl")
_include_src("initialize.jl")
_include_mathcore("find_matrix_vertex.jl") # before regime files
_include_mathcore("d_stable.jl")
using .DStable: judge_dstable
export judge_dstable

_include_mathcore("perm_graph_core.jl")
_include_mathcore("matrix_inverse.jl")
_include_mathcore("graph_propagate.jl")

_include_src("helperfunctions.jl")
_include_src("qK_x_mapping.jl")
_include_src("catalysis_dynamics.jl")
_include_src("volume_calc_impl.jl")
_include_src("numeric.jl")

# Regime models and APIs
_include_src("RegimeCore.jl")
_include_src("BindingRegime.jl")

# Regime graph APIs
_include_src("BindingRegimeGraph.jl")
_include_src("utils", "recession_geometry.jl")
_include_src("utils", "recession_graph.jl")

# Higher-level workflows, rendering, and compatibility
_include_src("FiberChamber.jl")
_include_src("SIMO.jl")
_include_src("RegimeConstraints.jl")
_include_src("steady_state_regimes.jl")
_include_src("regime_assign.jl")
_include_src("symbolics.jl")
_include_src("steady_state_stability.jl")
_include_src("steady_state_projection.jl")
_include_src("steady_state_graph.jl")
_include_src("steady_state_simo_topology.jl")
_include_src("steady_state_simo.jl")
_include_src("finite_steady_state_diagnostics.jl")
_include_src("finite_steady_states.jl")
_include_src("RegimeAnalysis.jl")
_include_src("RegimeIntegration.jl")
_include_src("RegimeMonteCarlo.jl")
_include_src("visualize.jl")
_include_src("old_api.jl")

end # module
