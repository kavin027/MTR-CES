> For current article numbers and analysis coverage, see the [main index](../README.md). Numbers below refer to the archived analysis.

> The table crosswalk below describes the historical analyses. See extra.pdf and the package index for the current scope. See the [current numerical index](../README.md) for the latest crosswalk.

# Expanded results for Section 5

[Open the complete numerical tables](expanded.pdf). Each PDF bookmark opens one analysis. D06, D08 and D11 give subgroup details only. Use [the eight-dataset tables](../selection/README.md) for the full means in Tables 6–8. D05 through D26 are stable archive identifiers carried over from the original numerical tables. The paper uses the current numbers in the middle column.

| Archive | Current manuscript | Contents |
|---|---|---|
| [D05](expanded.pdf#page=1) | Sections 5.1, 5.2 and 5.6 | All 14 methods on the six benchmarks, including Seq8 and Hull10 |
| [D06](expanded.pdf#page=2) | Section 5.2, Table 6 | Logistics and insurance |
| [D07](expanded.pdf#page=3) | Section 5.1, external comparisons | Invalid outputs and fallback predictions |
| [D08](expanded.pdf#page=4) | Table 7 | Request-dependent selection |
| [D09](expanded.pdf#page=5) | Single-choice diagnostics | Second and third choices in a six-example pool |
| [D10](expanded.pdf#page=6) | Crossed-choice diagnostics | Crossed Frank–Wolfe and CES choices |
| [D11](expanded.pdf#page=7) | Table 8 | Identical candidate pools |
| [D12](expanded.pdf#page=8) | Archived subgroup results | [Table 9](../fits/table9.csv) gives all four fits on each of eight datasets and their equal-weight means. |
| [D13](expanded.pdf#page=9) | Archived subgroup comparisons | Use [Table 10](../interaction/table10.csv) for both selectors on eight datasets and the unified intervals |
| [D14](expanded.pdf#page=10) | Archived subgroup comparisons | [Table 11](../paths/table11.csv) reports paired changes in both steps for each dataset and the equal-weight mean |
| [D15](expanded.pdf#page=11) | Archived subgroup comparisons | [Table 12](../ties/table12.csv) gives the eight-dataset comparison of third-example choices. |
| [D16](expanded.pdf#page=12) | Table 13, counts | Paired flows for the two edge classifiers |
| [D17](expanded.pdf#page=13) | Table 13, rates | Protection and correction rates |
| [D18](expanded.pdf#page=14) | Figure 3 and Section 5.4 | Two reversals in the reference margin |
| [D19](expanded.pdf#page=15) | Figure 4 and Section 5.5 | Agreement and retention by catalog |
| [D20](expanded.pdf#page=16) | Table 14 | Which changes reach the winning intent |
| [D21](expanded.pdf#page=17) | Table 15, decision checks | Prospective and retrospective checks |
| [D22](expanded.pdf#page=18) | Table 15, pool and decision checks | Unique vertices and certified decisions |
| [D23](expanded.pdf#page=19) | Section 5.5, support restrictions | Support restrictions and gain retention |
| [D24](expanded.pdf#page=20) | Table 16 | Classification under wider searches |
| [D25](expanded.pdf#page=21) | Section 5.6, enumeration | Historical enumeration measurements |
| [D26](expanded.pdf#page=22) | Table 17 | Matched latency measurements |

The [four-system comparison](../external/README.md) gives the accuracy and end-to-end timing results in manuscript Table 5. D05 adds the broader classification controls.

## Reading the comparisons

- D08 averages 100 reassignments on fixed requests. Its ranges describe variation across assignments. D09 separates two multiplicity families. D10 holds the final projection fixed. D11 varies the per-request pool within Full registration.
- D12 to D15 keep the selected vertices fixed when changing the fit. E permits edges, S the sequential segment, H their union and T the closed triangle. The two paths through S and H have different intermediate feasible regions.
- D16 to D18 describe label-dependent outcomes after prediction. See [the ACID rows](../interaction/acid_flows.csv) for the four stratified comparisons in Table 13. The earlier pooled counts are retained for checking.
- D19 and D22 include many comparisons per request. D20 and D21 use one label per request and setting. Only the decision check against C is certified. Verification does not imply correct ground truth.
- D23 to D26 separate additional support from broader search. The two latency sessions use different implementations. D26 compares the five matched methods. Use D25 only within its own enumeration experiment.
- In Section 5.7, the six MICCS draws reuse 8,800 requests. The second largest intent contributed −29 to the interaction at Cap-10. Omitting that intent raised the interaction to 2.15 points and reduced the net protection-minus-correction contrast per request to 0.24 points [−0.37, 0.84]. All candidate intents remained eligible.

## Reproduction scope

Run the [main verifier](../README.md) from the root of the extracted package. It checks the numerical inputs and aggregate replays listed there. The PDF is an archival rendering of the reported tables. It retains supporting comparisons for which public per-request outputs are unavailable, including D05 to D07 and D09. The replay does not rerun external models or reconstruct private requests. To rebuild the expanded tables separately, run pdflatex twice on expanded.tex in this directory. The TeX file is self-contained apart from standard packages.
