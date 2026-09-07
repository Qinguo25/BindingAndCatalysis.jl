# CDN3 SISO function types (input tA, output = one dimer)

Model: 3 monomers (A, B, C), 6 dimers (AA, BB, CC, AB, AC, BC),
62 binding regimes, 376 SISO paths along the tA axis.

A **function type** is the monotonicity class of the response, i.e. the
sequence of signs of the reaction-order profile (log-log slopes of the
output against tA, one slope per regime along the path).
The volume share is the Gaussian-sampled volume of the path condition
polyhedra (time-limited Monte Carlo, indicative).


## tA -> AA

tA -> AA:  5 response shapes, 1 function type(s)

| function type | sign | reaction-order profile | # paths | volume share | example path |
|---|---|---|---|---|---|
| monotone increasing | `[1]` | `[2.0, 1.0]` | 140 | 50.71% | `(A,B,C) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| monotone increasing | `[1]` | `[2.0, +Inf, 2.0, 1.0]` | 128 | 18.52% | `(AB,B,C) -> (AB,B,AC) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| monotone increasing | `[1]` | `[2.0, +Inf, 1.0]` | 68 | 28.49% | `(AB,B,C) -> (AB,B,AC) -> (AB,AB,AC) -> (AA,AB,AC)` |
| monotone increasing | `[1]` | `[2.0, +Inf, 2.0, +Inf, 2.0, 1.0]` | 20 | 1.04% | `(AB,B,C) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| monotone increasing | `[1]` | `[2.0, +Inf, 2.0, +Inf, 1.0]` | 20 | 1.24% | `(AB,B,C) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (AA,AB,AC)` |

## tA -> BB

tA -> BB:  32 response shapes, 3 function type(s)

| function type | sign | reaction-order profile | # paths | volume share | example path |
|---|---|---|---|---|---|
| flat then decreasing | `[0-1]` | `[0.0, -2.0, -1.0]` | 46 | 11.55% | `(A,B,C) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -1.0]` | 84 | 41.52% | `(A,B,C) -> (A,B,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, 2.0, 0.0, -2.0, -1.0]` | 4 | 0.09% | `(A,BC,C) -> (A,BC,AC) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, 2.0, 0.0, -1.0]` | 4 | 0.09% | `(A,BC,C) -> (A,BC,AC) -> (A,B,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, 2.0, -2.0, -1.0]` | 2 | 0.35% | `(A,BC,C) -> (A,BC,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, 2.0, 1.0, 0.0, -1.0]` | 4 | 0.08% | `(A,BC,C) -> (A,BC,AC) -> (AA,BC,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, 2.0, 1.0, -1.0]` | 2 | 0.23% | `(A,BC,C) -> (A,BC,AC) -> (AA,BC,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, 1.0, 0.0, -1.0]` | 12 | 1.06% | `(A,BC,C) -> (AA,BC,C) -> (AA,BC,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, 1.0, -1.0]` | 6 | 4.37% | `(A,BC,C) -> (AA,BC,C) -> (AA,BC,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -2.0, -1.0]` | 70 | 9.80% | `(AB,B,C) -> (AB,B,AC) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -1.0]` | 40 | 14.89% | `(AB,B,C) -> (AB,B,AC) -> (AB,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -2.0, -Inf, -2.0, -1.0]` | 10 | 0.52% | `(AB,B,C) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -2.0, -Inf, -1.0]` | 10 | 0.62% | `(AB,B,C) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, NaN, -Inf, -2.0, -1.0]` | 6 | 0.84% | `(AC,B,C) -> (AC,B,AC) -> (AC,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, NaN, -Inf, -1.0]` | 6 | 1.11% | `(AC,B,C) -> (AC,B,AC) -> (AC,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -2.0, -Inf, -2.0, -1.0]` | 6 | 0.93% | `(AC,B,C) -> (AC,AB,C) -> (AC,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -2.0, -Inf, -1.0]` | 6 | 1.95% | `(AC,B,C) -> (AC,AB,C) -> (AC,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, 2.0, 0.0, -2.0, -1.0]` | 4 | 0.12% | `(AC,BC,C) -> (AC,BC,AC) -> (A,BC,AC) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, 2.0, 0.0, -1.0]` | 4 | 0.13% | `(AC,BC,C) -> (AC,BC,AC) -> (A,BC,AC) -> (A,B,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, +Inf, 2.0, -2.0, -1.0]` | 2 | 0.38% | `(AC,BC,C) -> (AC,BC,AC) -> (A,BC,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, 2.0, 1.0, 0.0, -1.0]` | 4 | 0.10% | `(AC,BC,C) -> (AC,BC,AC) -> (A,BC,AC) -> (AA,BC,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, +Inf, 2.0, 1.0, -1.0]` | 2 | 0.24% | `(AC,BC,C) -> (AC,BC,AC) -> (A,BC,AC) -> (AA,BC,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, 1.0, 0.0, -1.0]` | 4 | 0.89% | `(AC,BC,C) -> (AC,BC,AC) -> (AA,BC,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, +Inf, 1.0, -1.0]` | 2 | 2.17% | `(AC,BC,C) -> (AC,BC,AC) -> (AA,BC,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, NaN, 0.0, -2.0, -1.0]` | 4 | 0.31% | `(AC,BC,C) -> (AC,BC,AC) -> (AC,B,AC) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, NaN, 0.0, -1.0]` | 12 | 1.64% | `(AC,BC,C) -> (AC,BC,AC) -> (AC,B,AC) -> (A,B,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, NaN, 0.0, -Inf, -2.0, -1.0]` | 4 | 0.00% | `(AC,BC,C) -> (AC,BC,AC) -> (AC,B,AC) -> (AB,B,AC) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, NaN, 0.0, -Inf, -1.0]` | 4 | 0.00% | `(AC,BC,C) -> (AC,BC,AC) -> (AC,B,AC) -> (AB,B,AC) -> (AB,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, NaN, -Inf, -2.0, -1.0]` | 4 | 0.40% | `(AC,BC,C) -> (AC,BC,AC) -> (AC,B,AC) -> (AC,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, NaN, -Inf, -1.0]` | 4 | 0.75% | `(AC,BC,C) -> (AC,BC,AC) -> (AC,B,AC) -> (AC,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, +Inf, -Inf, -2.0, -1.0]` | 2 | 0.80% | `(AC,BC,C) -> (AC,BC,AC) -> (AC,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, +Inf, -Inf, -1.0]` | 2 | 2.05% | `(AC,BC,C) -> (AC,BC,AC) -> (AC,AB,AC) -> (AA,AB,AC)` |

## tA -> CC

tA -> CC:  32 response shapes, 3 function type(s)

| function type | sign | reaction-order profile | # paths | volume share | example path |
|---|---|---|---|---|---|
| flat then decreasing | `[0-1]` | `[0.0, -2.0, -1.0]` | 46 | 11.57% | `(A,B,C) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -1.0]` | 84 | 41.55% | `(A,B,C) -> (A,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, 2.0, 0.0, -2.0, -1.0]` | 4 | 0.09% | `(A,B,BC) -> (A,AB,BC) -> (A,AB,C) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, 2.0, 0.0, -1.0]` | 4 | 0.09% | `(A,B,BC) -> (A,AB,BC) -> (A,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, 2.0, -2.0, -1.0]` | 2 | 0.35% | `(A,B,BC) -> (A,AB,BC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, 2.0, 1.0, 0.0, -1.0]` | 4 | 0.08% | `(A,B,BC) -> (A,AB,BC) -> (AA,AB,BC) -> (AA,AB,C) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, 2.0, 1.0, -1.0]` | 2 | 0.24% | `(A,B,BC) -> (A,AB,BC) -> (AA,AB,BC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, 1.0, 0.0, -1.0]` | 12 | 1.07% | `(A,B,BC) -> (AA,B,BC) -> (AA,AB,BC) -> (AA,AB,C) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, 1.0, -1.0]` | 6 | 4.35% | `(A,B,BC) -> (AA,B,BC) -> (AA,AB,BC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -2.0, -Inf, -2.0, -1.0]` | 6 | 0.94% | `(AB,B,C) -> (AB,B,AC) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -2.0, -Inf, -1.0]` | 6 | 1.96% | `(AB,B,C) -> (AB,B,AC) -> (AB,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, NaN, -Inf, -2.0, -1.0]` | 6 | 0.84% | `(AB,B,C) -> (AB,AB,C) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, NaN, -Inf, -1.0]` | 6 | 1.12% | `(AB,B,C) -> (AB,AB,C) -> (AB,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -2.0, -1.0]` | 70 | 9.76% | `(AB,B,C) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -1.0]` | 40 | 14.84% | `(AB,B,C) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, 2.0, 0.0, -2.0, -1.0]` | 4 | 0.12% | `(AB,B,BC) -> (AB,AB,BC) -> (A,AB,BC) -> (A,AB,C) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, 2.0, 0.0, -1.0]` | 4 | 0.13% | `(AB,B,BC) -> (AB,AB,BC) -> (A,AB,BC) -> (A,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, +Inf, 2.0, -2.0, -1.0]` | 2 | 0.39% | `(AB,B,BC) -> (AB,AB,BC) -> (A,AB,BC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, 2.0, 1.0, 0.0, -1.0]` | 4 | 0.10% | `(AB,B,BC) -> (AB,AB,BC) -> (A,AB,BC) -> (AA,AB,BC) -> (AA,AB,C) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, +Inf, 2.0, 1.0, -1.0]` | 2 | 0.24% | `(AB,B,BC) -> (AB,AB,BC) -> (A,AB,BC) -> (AA,AB,BC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, 1.0, 0.0, -1.0]` | 4 | 0.90% | `(AB,B,BC) -> (AB,AB,BC) -> (AA,AB,BC) -> (AA,AB,C) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, +Inf, 1.0, -1.0]` | 2 | 2.19% | `(AB,B,BC) -> (AB,AB,BC) -> (AA,AB,BC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, NaN, 0.0, -2.0, -1.0]` | 4 | 0.32% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (A,AB,C) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, NaN, 0.0, -1.0]` | 12 | 1.65% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (A,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, NaN, -Inf, -2.0, -1.0]` | 4 | 0.40% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, NaN, -Inf, -1.0]` | 4 | 0.75% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (AB,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, NaN, 0.0, -Inf, -2.0, -1.0]` | 4 | 0.00% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then flat then decreasing | `[010-1]` | `[0.0, +Inf, NaN, 0.0, -Inf, -1.0]` | 4 | 0.00% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, +Inf, -Inf, -2.0, -1.0]` | 2 | 0.80% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then increasing then decreasing | `[01-1]` | `[0.0, +Inf, -Inf, -1.0]` | 2 | 2.05% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -2.0, -Inf, -2.0, -1.0]` | 10 | 0.52% | `(AC,B,C) -> (AC,B,AC) -> (AB,B,AC) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -2.0, -Inf, -1.0]` | 10 | 0.62% | `(AC,B,C) -> (AC,B,AC) -> (AB,B,AC) -> (AB,AB,AC) -> (AA,AB,AC)` |

## tA -> AB

tA -> AB:  16 response shapes, 1 function type(s)

| function type | sign | reaction-order profile | # paths | volume share | example path |
|---|---|---|---|---|---|
| increasing then flat | `[10]` | `[1.0, 0.0]` | 52 | 12.90% | `(A,B,C) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, 0.5, 0.0]` | 66 | 34.41% | `(A,B,C) -> (A,B,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, 2.0, 1.0, 0.0]` | 6 | 0.32% | `(A,BC,C) -> (A,BC,AC) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, 2.0, 1.0, 0.5, 0.0]` | 8 | 0.17% | `(A,BC,C) -> (A,BC,AC) -> (A,B,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, 2.0, 0.0]` | 2 | 0.35% | `(A,BC,C) -> (A,BC,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, 0.5, 1.0, 0.5, 0.0]` | 12 | 1.06% | `(A,BC,C) -> (AA,BC,C) -> (AA,BC,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, 0.5, 1.0, 0.0]` | 6 | 4.37% | `(A,BC,C) -> (AA,BC,C) -> (AA,BC,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, NaN, 0.0]` | 118 | 24.69% | `(AB,B,C) -> (AB,B,AC) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 1.0, 0.0]` | 12 | 4.02% | `(AC,B,C) -> (AC,B,AC) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 1.0, 0.5, 0.0]` | 24 | 4.35% | `(AC,B,C) -> (AC,B,AC) -> (A,B,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 0.5, 0.0]` | 10 | 5.29% | `(AC,B,C) -> (AC,B,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 1.0, NaN, 0.0]` | 20 | 1.14% | `(AC,B,C) -> (AC,B,AC) -> (AB,B,AC) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, NaN, 0.0]` | 24 | 5.95% | `(AC,B,C) -> (AC,B,AC) -> (AC,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 2.0, 1.0, 0.0]` | 6 | 0.36% | `(AC,BC,C) -> (AC,BC,AC) -> (A,BC,AC) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 2.0, 1.0, 0.5, 0.0]` | 8 | 0.23% | `(AC,BC,C) -> (AC,BC,AC) -> (A,BC,AC) -> (A,B,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 2.0, 0.0]` | 2 | 0.38% | `(AC,BC,C) -> (AC,BC,AC) -> (A,BC,AC) -> (A,AB,AC) -> (AA,AB,AC)` |

## tA -> AC

tA -> AC:  16 response shapes, 1 function type(s)

| function type | sign | reaction-order profile | # paths | volume share | example path |
|---|---|---|---|---|---|
| increasing then flat | `[10]` | `[1.0, 0.0]` | 52 | 12.92% | `(A,B,C) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, 0.5, 0.0]` | 66 | 34.41% | `(A,B,C) -> (A,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, 2.0, 1.0, 0.0]` | 6 | 0.33% | `(A,B,BC) -> (A,AB,BC) -> (A,AB,C) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, 2.0, 1.0, 0.5, 0.0]` | 8 | 0.18% | `(A,B,BC) -> (A,AB,BC) -> (A,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, 2.0, 0.0]` | 2 | 0.35% | `(A,B,BC) -> (A,AB,BC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, 0.5, 1.0, 0.5, 0.0]` | 12 | 1.07% | `(A,B,BC) -> (AA,B,BC) -> (AA,AB,BC) -> (AA,AB,C) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, 0.5, 1.0, 0.0]` | 6 | 4.35% | `(A,B,BC) -> (AA,B,BC) -> (AA,AB,BC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 1.0, 0.0]` | 12 | 4.05% | `(AB,B,C) -> (AB,AB,C) -> (A,AB,C) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 1.0, 0.5, 0.0]` | 24 | 4.36% | `(AB,B,C) -> (AB,AB,C) -> (A,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 0.5, 0.0]` | 10 | 5.31% | `(AB,B,C) -> (AB,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, NaN, 0.0]` | 24 | 5.95% | `(AB,B,C) -> (AB,AB,C) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 1.0, NaN, 0.0]` | 20 | 1.14% | `(AB,B,C) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 2.0, 1.0, 0.0]` | 6 | 0.36% | `(AB,B,BC) -> (AB,AB,BC) -> (A,AB,BC) -> (A,AB,C) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 2.0, 1.0, 0.5, 0.0]` | 8 | 0.23% | `(AB,B,BC) -> (AB,AB,BC) -> (A,AB,BC) -> (A,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, +Inf, 2.0, 0.0]` | 2 | 0.39% | `(AB,B,BC) -> (AB,AB,BC) -> (A,AB,BC) -> (A,AB,AC) -> (AA,AB,AC)` |
| increasing then flat | `[10]` | `[1.0, NaN, 0.0]` | 118 | 24.60% | `(AC,B,C) -> (AC,B,AC) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |

## tA -> BC

tA -> BC:  21 response shapes, 1 function type(s)

| function type | sign | reaction-order profile | # paths | volume share | example path |
|---|---|---|---|---|---|
| flat then decreasing | `[0-1]` | `[0.0, -1.0, -2.0, -1.0]` | 28 | 4.98% | `(A,B,C) -> (A,B,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -1.0, -0.5, -1.0]` | 40 | 9.65% | `(A,B,C) -> (A,B,AC) -> (AA,B,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -0.5, -1.0]` | 84 | 28.67% | `(A,B,C) -> (AA,B,C) -> (AA,B,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -2.0, -1.0]` | 8 | 1.47% | `(A,B,BC) -> (A,AB,BC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -1.0]` | 24 | 14.04% | `(A,B,BC) -> (A,AB,BC) -> (AA,AB,BC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -1.0, -Inf, -2.0, -1.0]` | 12 | 1.87% | `(AB,B,C) -> (AB,B,AC) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -1.0, -Inf, -1.0]` | 12 | 3.91% | `(AB,B,C) -> (AB,B,AC) -> (AB,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -1.0, -2.0, -1.0]` | 12 | 3.08% | `(AB,B,C) -> (AB,AB,C) -> (A,AB,C) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -1.0, -0.5, -1.0]` | 24 | 6.24% | `(AB,B,C) -> (AB,AB,C) -> (A,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -0.5, -1.0]` | 12 | 7.99% | `(AB,B,C) -> (AB,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -2.0, -1.0]` | 12 | 1.68% | `(AB,B,C) -> (AB,AB,C) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -1.0]` | 12 | 2.23% | `(AB,B,C) -> (AB,AB,C) -> (AB,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -1.0, -Inf, -2.0, -1.0]` | 12 | 1.04% | `(AB,B,C) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, -Inf, -1.0, -Inf, -1.0]` | 12 | 1.24% | `(AB,B,C) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, NaN, -Inf, -1.0, -2.0, -1.0]` | 8 | 0.63% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (A,AB,C) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, NaN, -Inf, -1.0, -0.5, -1.0]` | 16 | 0.68% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (A,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, NaN, -Inf, -0.5, -1.0]` | 8 | 2.61% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (AA,AB,C) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, NaN, -Inf, -2.0, -1.0]` | 12 | 2.39% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (AB,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, NaN, -Inf, -1.0]` | 12 | 5.60% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (AB,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, NaN, -Inf, -1.0, -Inf, -2.0, -1.0]` | 8 | 0.00% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (A,AB,AC) -> (AA,AB,AC)` |
| flat then decreasing | `[0-1]` | `[0.0, NaN, -Inf, -1.0, -Inf, -1.0]` | 8 | 0.00% | `(AB,B,BC) -> (AB,AB,BC) -> (AB,AB,C) -> (AC,AB,C) -> (AC,AB,AC) -> (AA,AB,AC)` |
