# First-edge choice and contraction of the remaining error

Run `python -B evidence/product110/verify.py` from the release root to check Eq. (29). The script uses the standard library. It compares every count with [checks.csv](checks.csv) in read-only mode. The optional `--write` refreshes that file. The derivation and the limiting statement are in the paper.

## Finite checks of the equality family

The coordinates in Section 3.5.3 use square roots. We keep exact rational arithmetic by assigning the four orthogonal axes squared lengths 1, r², s², s². For each t = i/102, i = 1 through 50, the script checks the tied first choice, the anchored midpoint optimum, both possible completions, the two factors and the loss ratio. A second case decreases k by t/10000, making the first choice unique. The coordinates and query change together. These checks illustrate the specified family on the curve k = t/(1+t). They do not establish sharpness for arbitrary independent choices of the two factors.

## Archived open decisions

The input rows in [directions.csv](../support107/directions.csv) and [open.csv](../witness106/open.csv) share a documented geometry order. Each row describes the winning intent of anchored search A on a request whose first edge fails to beat the best A rival. The settings are analyzed separately. The parent [geometry verifier](../support107/verify.py) reconstructs the gains and joint fit from scalar products, checks support order and validates the correspondence of these rows. The product verifier also checks shared identifiers, gains and lengths. No method is changed or run on a new split.

Write U for squared first-edge length, cᵢ for the inner product between the outside direction xᵢ−y and the first edge, and Lᵢ for squared outside length. To evaluate β, shift each optimal direction back to a using y−a = t(b−a). To evaluate κ_S, form the projected Gram entries (〈xᵢ−y,xⱼ−y〉−cᵢcⱼ/U)/√(LᵢLⱼ). For two outside directions, minimize the quadratic along their closed segment, clipping the minimizing coefficient to [0,1]. For a singleton use its diagonal entry. The two outside indices are distinct from the first pair. The reference support can retain b with a positive coefficient when only one outside index contributes.

The archived gain from the first step is t²U. Adding it to G gives G_A. The anchored margin equals G−ρ. In [checks.csv](checks.csv), each pass requires this margin to exceed the corresponding excess-cost bound by more than 10⁻¹⁰.

| Column | Bound on excess over A |
|---|---|
| product_pass | (1−κ_S)(1−β)G_A |
| angle_pass | (1−κ_S)G |
| gamma_pass | G−Γ |
| joint_pass | G minus the observed joint gain |

Counts refer to agreement with the A winner, including its errors. They cover only the 4,253 Full and 5,747 Cap-10 open decisions and do not estimate accuracy. All four checks use the optimal reference offline.
