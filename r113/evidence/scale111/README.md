# First-edge gain and attainable improvement

Run `python -B evidence/scale111/verify.py` from the extracted root with Python 3.13 and NumPy. The default compares the reconstructed rows with scale.csv. Only --write regenerates the file.

The scope is a unit query, unit examples, nearest initialization and a full search of all edges containing that example. Gain is reduction in squared distance relative to using the nearest example alone. The known segment search does not change. The scalar upper bound also applies to convex combinations with more than three records. Sharpness allows zero weights and tied nearest records. It does not imply that arbitrary strictly separated intent catalogs attain the bound.

The proof follows a common-step averaging comparison used by [Barron, Eq. 46](https://pages.cs.wisc.edu/~brecht/cs838docs/93.Barron.Universal.pdf#page=9) and [Li, Condat and Richtárik, Eq. 90](https://arxiv.org/pdf/2612.20602#page=35). For a feasible displacement u and gain G, a common step t yields g >= t G - t^3 after bounding the mean squared chord by twice the norm of u and completing the square. This already implies the power bound. Nearest initialization caps each directional inner product at half the squared chord. Taking the smaller bound before optimizing yields the three branches. We make no priority claim for the greedy update or the power exponent.

The script checks 251 rational constructions, including all junctions. A separate 1,001 by 2,001 scalar grid is a numerical check of the envelope. The analytical proof is in the article. Each row pairs the winning class under A in support107/directions.csv with witness106/open.csv in archived order. The script verifies matching categories, edge gaps, step gains and signs before reconstructing g = t² times edge_sq and G_A = g + G. Residual loss is G minus joint_gain. Archived product counts are read from product110/checks.csv and separately checked by that module.

Rows with catalog POOL group decisions across datasets without reweighting. Outside counts of 1 and 2 distinguish retaining and dropping the selected second vertex in the positive optimum. The all row combines them. Open means that the first edge does not already defeat A's strongest competing intent. These data omit the easy decisions, involve reused queries across settings and describe winners under A, regardless of annotation. They cannot estimate performance on new datasets or validate the full hull numerically. No labels, embeddings, search rules or measured times were changed.

For each subset, median_product_fraction and median_loss_fraction report medians of the dimensionless product bound and realized loss divided by the anchored gain, respectively. The code reconstructs the product geometrically. For each partner outside the first edge, remove its component along that edge after normalization. For two directions the squared distance of the origin to their segment gives kappa. The partner angle beta is calculated after shifting the origin back to the anchor. Table 10b uses the Product counts in this table and checks their source via product110.

To render the revised Figure 4 with the optimal direction in the legend, use Matplotlib and run the following optional command from the extracted root.

    python -B evidence/scale111/plot.py manuscript/fig/retention.pdf

This reuses angle108/decomposition.csv. The earlier plot script is retained for historical traceability.
