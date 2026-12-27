# Interpolation and class competition

Use python -B article.py at the package root or pass the manuscript directory with --check. This computation needs only grouped counts. It makes no use of the raw text or per-query identifiers.

## Table 8a

The four indicator columns of nested_counts.csv refer to correctness of the nearest vertex, the projection on the first segment of the CES path, the closest of the three CES edges and joint projection on this triangle. Within each setting and dataset, accuracy weights each request equally. Macro recall averages the rates of the reference strata with observations. The summary averages these scores equally across the eight datasets. Each of the four columns uses the original predictions or fixed stored supports. The last two scores must agree with fits/table9.csv for the CES row.

## Table 9

The four binary fields in paired_opening.csv are grouped correctness indicators. Edge and filled are the actual CES edge and triangle predictions. Reference_only uses the triangle cost for the evaluation reference class and edge costs for every other class. Rivals_only uses the edge cost for the reference class and triangle costs for all other classes. Use the original tie order. The two mixed predictions use the reference for retrospective accounting only. They are unavailable to a deployed classifier.

- Potential fixes count edge errors corrected with reference_only. Actual fixes count edge errors corrected with filled.
- At risk counts correct edge decisions lost with rivals_only. Losses count correct edge decisions lost with filled.
- Potential fixes minus fixes gives blocked corrections. At risk minus losses gives protected decisions.
- Both counts are per request, even when several rivals can change the decision. These denominators differ from the shared successes in Figure 3, which compares two selection rules.

The summary row adds counts and gives each dataset equal weight for differences in percentage points. The verification checks the two inclusion relations as well as consistency with the original paired outcomes and the edge accuracy for each setting. The bootstrap intervals in the article come from the original paired analyses. Neither of the retrospective decompositions changes the original predictions.
