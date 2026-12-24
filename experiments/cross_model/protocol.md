# Cross-model pilot v1

Freeze before sampling. Eight SHA-256 ranked items per corpus, no replacement.
Three fixed models, temperature 0.2. One shared first answer. Solo reviews twice,
fixed adds an isolated peer and integration, adaptive repairs public failures
or stops on a passed example, otherwise seeks independent replication before
integration. All three have three slots including the draft. Empty or invalid
replies consume slots. No model or task fallback. Shared requests are charged
to each arm, identical responses replayed once per identical packet and ordinal.
At most seven physical calls per pair (504 total), $0.0015 each.
One-shot is a lower-cost reference. Primary paired endpoint is adaptive minus
solo correctness. Secondary endpoints are fixed, one-shot, token and cost deltas.
Count all scheduled cells, report infrastructure failures. Cluster across models
by task. No tuning on grades. No universal extrapolation.

HumanEval uses the prompt including doctests, then original check. Sanitized
MBPP uses the prompt and first assertion, then remaining assertions. GSM8K
test uses Python solve(), finite numeric output, final absolute error <=1e-6.
All selections frozen before scoring. These are transformed slices.
