# Version 2 results

The protocol was fixed first: `docs/PROTOCOL_V2.md`. Errors are in units of the spread between species making the same kind of call. They cannot be compared with version 1.

## Verdict

The final model was fixed in advance as the blend (step g).

| Test | All species | Toothed whales |
| --- | --- | --- |
| Lower error than the old method | no (0.877 against 0.849) | yes, but not clearly (0.786 against 0.790) |
| Clear win over the group mean | no | yes |
| Clear win over equipment | no | no |

**The success condition is not met.**

## Ablation on the frozen benchmark

25 species, 18 of them toothed. Brackets are 95% bootstrap intervals of the paired difference per species. Negative is better.

| Model | All species | Toothed whales | Toothed: change from old | Toothed: against group mean | Toothed: against equipment |
| --- | --- | --- | --- | --- | --- |
| Old method (version 1) | 0.849 | 0.790 |  | -0.091 [-0.195, +0.002] | -0.070 [-0.192, +0.032] |
| Group mean | 0.902 | 0.881 | +0.091 [-0.002, +0.197] |  | +0.021 [-0.005, +0.045] |
| Nearest relative | 0.898 | 0.872 | +0.082 [-0.012, +0.179] | -0.009 [-0.166, +0.132] | +0.012 [-0.159, +0.161] |
| Body length only | 0.949 | 0.832 | +0.042 [-0.030, +0.125] | -0.049 [-0.130, +0.041] | -0.027 [-0.114, +0.072] |
| Equipment only | 0.805 | 0.860 | +0.070 [-0.032, +0.193] | -0.021 [-0.047, +0.005] |  |
| a. Robust tape averages | 0.827 | 0.800 | +0.010 [-0.007, +0.027] | -0.081 [-0.178, +0.003] | -0.060 [-0.172, +0.035] |
| b. Tape noise | 0.827 | 0.765 | -0.025 [-0.039, -0.012] | -0.116 [-0.225, -0.018] | -0.095 [-0.216, +0.011] |
| c. Body length covariate | 0.919 | 0.785 | -0.006 [-0.052, +0.048] | -0.097 [-0.217, +0.012] | -0.075 [-0.204, +0.039] |
| d. Shrinkage to group mean | 0.883 | 0.809 | +0.019 [+0.003, +0.036] | -0.072 [-0.172, +0.012] | -0.050 [-0.163, +0.043] |
| e. Tape-level model | 1.003 | 0.787 | -0.003 [-0.050, +0.046] | -0.094 [-0.192, +0.002] | -0.073 [-0.182, +0.033] |
| f. 150 dated trees | 0.841 | 0.773 | -0.017 [-0.038, +0.003] | -0.108 [-0.207, -0.017] | -0.087 [-0.201, +0.011] |
| g. Blend (final) | 0.877 | 0.786 | -0.005 [-0.045, +0.044] | -0.096 [-0.175, -0.016] | -0.074 [-0.165, +0.015] |

Step b has the lowest error for toothed whales. It is one of seven steps and was not the model chosen in advance, so it is a lead to confirm on new recordings, not a result.

## Controls

- **Shuffled trees** (5000 permutations within groups). Old method, toothed whales: 0.790 against 0.897 shuffled, p = 0.0008. Final model: p = 0.0126 for toothed whales, p = 0.137 for all species.
- **Background noise instead of calls.** Old method, toothed whales: 0.883, group mean 0.843, p = 0.98. The tree finds nothing in the noise.
- **Noise ceiling.** Two random halves of a species' tapes differ by 0.96 for toothed whales and 1.18 overall. A perfect model would still score about half of that.
- **Interval coverage.** Old method: 46%, 74% and 90% for the 50, 80 and 95% intervals. Final model: 51%, 79% and 92%.
- **Baleen whales.** Equipment alone scores 0.665, the group mean 0.955 and the old method 1.001. With 7 species, sample rate predicts the voice better than ancestry. Recordists may have chosen low rates for low voices, so this cannot be separated here.
- **Mean blend weights** (tree, group mean, body length): whistle [0.65, 0.0, 0.35], pulsed [0.18, 0.72, 0.1], baleen call [0.21, 0.71, 0.07].

## A detector flaw found afterwards

A test showed that ridges inside loud bursts could be labelled as whistles. The frozen benchmark was left as it was. The rule was fixed without tuning and everything was run once more on a separate benchmark, with the same conclusion: final 0.865 against 0.836 for all species, 0.768 against 0.772 for toothed whales.

| Model | All species | Toothed whales | Toothed: change from old | Toothed: against group mean | Toothed: against equipment |
| --- | --- | --- | --- | --- | --- |
| Old method (version 1) | 0.836 | 0.772 |  | -0.117 [-0.226, -0.019] | -0.095 [-0.222, +0.012] |
| Group mean | 0.907 | 0.889 | +0.117 [+0.018, +0.227] |  | +0.022 [-0.005, +0.046] |
| Nearest relative | 0.895 | 0.869 | +0.097 [+0.005, +0.190] | -0.020 [-0.178, +0.121] | +0.002 [-0.171, +0.153] |
| Body length only | 0.962 | 0.851 | +0.079 [-0.002, +0.166] | -0.038 [-0.123, +0.057] | -0.016 [-0.110, +0.089] |
| Equipment only | 0.811 | 0.867 | +0.095 [-0.012, +0.223] | -0.022 [-0.047, +0.005] |  |
| a. Robust tape averages | 0.818 | 0.789 | +0.016 [-0.003, +0.037] | -0.100 [-0.200, -0.013] | -0.079 [-0.196, +0.020] |
| b. Tape noise | 0.816 | 0.749 | -0.023 [-0.038, -0.009] | -0.140 [-0.249, -0.041] | -0.118 [-0.240, -0.012] |
| c. Body length covariate | 0.921 | 0.787 | +0.015 [-0.030, +0.066] | -0.102 [-0.231, +0.014] | -0.080 [-0.219, +0.042] |
| d. Shrinkage to group mean | 0.865 | 0.785 | +0.012 [+0.001, +0.024] | -0.104 [-0.213, -0.011] | -0.083 [-0.204, +0.019] |
| e. Tape-level model | 1.009 | 0.795 | +0.023 [-0.020, +0.068] | -0.094 [-0.201, +0.011] | -0.072 [-0.190, +0.041] |
| f. 150 dated trees | 0.830 | 0.758 | -0.014 [-0.036, +0.006] | -0.131 [-0.234, -0.035] | -0.109 [-0.228, -0.006] |
| g. Blend (final) | 0.865 | 0.768 | -0.004 [-0.033, +0.029] | -0.120 [-0.213, -0.032] | -0.099 [-0.206, +0.000] |

## Audio models

Cosine between the predicted and the real position of a hidden species, relative to the average of its group.

| Model | Trained on | Toothed | Baleen |
| --- | --- | --- | --- |
| beats | AudioSet only | +0.02 (p = 0.206) | +0.44 (p = 0.089) |
| clap | no Watkins source listed by its authors | +0.03 (p = 0.194) | +0.47 (p = 0.115) |
| ast | ImageNet and AudioSet | -0.02 (p = 0.758) | +0.41 (p = 0.089) |
| beats_bio | trained on Watkins: not valid here | +0.03 (p = 0.206) | +0.33 (p = 0.103) |
