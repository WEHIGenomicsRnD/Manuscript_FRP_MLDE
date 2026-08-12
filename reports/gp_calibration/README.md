# Retrospective GP calibration analysis

The analysis used 71 unique single mutants across 52 residue positions.
The analysis averaged the two K51G measurements across rounds.
Scaling and PCA were fit on the full unlabelled candidate catalogue.
This matches the feature pipeline used in the campaign notebooks.
Predictive intervals include the GP likelihood noise.

## Position-grouped results

| Nominal coverage | Median observed coverage | 95% repeat range | Median interval width |
|---:|---:|---:|---:|
| 50% | 56.3% | 48.6% to 62.0% | 0.399 |
| 80% | 80.3% | 73.8% to 81.7% | 0.758 |
| 90% | 87.3% | 83.8% to 89.5% | 0.973 |
| 95% | 91.5% | 89.4% to 93.7% | 1.159 |

Median standardised residual SD was 1.092.
Median NLPD was 0.264.
Median baseline NLPD was 0.228.
Median GP NLPD improvement over baseline was -0.024.
Median prediction Spearman rho was -0.177.
Median correlation between predictive SD and absolute error was -0.093.
The median 95% interval width was 1.159.
This width was 80.5% of the observed response span.

Coverage values come from retrospective out-of-fold predictions.
They do not reproduce the historical round-by-round acquisition models.
Raw replicate measurements were unavailable for variant-specific noise estimates.
