# Protocol, version 2

Written before any version 2 error was computed. Later changes are listed at the end, with their reason.

## Physical exclusions

Published ranges come from Southall et al. 2019 (`data/reference/southall2019.json`). A recording can hold sound up to 0.45 of its sample rate. The analysis stops at 20 kHz for every species.

1. **Clicks are never measured from these files.** Most echolocation peaks lie above 20 kHz. Click values are quoted from the literature.
2. **Harbour porpoise: every feature is missing.** Its clicks peak at 125 to 200 kHz and the best files stop at 86 kHz. Southall et al. note that its low-frequency sounds have been explained as by-products or artefacts.
3. **Sperm whale: every feature is missing.** Its codas are made of clicks, so rule 1 applies.
4. **Truncated toothed whale recordings.** If a file stops below 90% of the lower of 20 kHz and the published upper limit, these are missing: dominant, upper edge, centroid, bandwidth, rolloff, entropy and sweep. The lower edge, duration and modulation stay.
5. **Truncated baleen recordings.** The published upper limits belong to rare sounds (slam, boing, clack, gunshot), so a low limit alone does not prove a loss. The same features are missing only if the file stops below the published limit and the call still has energy within 20 dB of its peak in the top 10% of the file's band.
6. **Wrong sound.** A clip is left out if its note says it holds no animal sound, or names another whale or dolphin species.

A species is judged on a call type if at least 5 recordings contain it. A feature needs at least 3 measured recordings.

## Call types

Whistle, pulsed, click, baleen_call or unknown, found by fixed rules on the spectrogram (`src/ancestral/v2/calls.py`). The rules are the same for every toothed whale. They are compared with the archivist's notes, which the detector never sees.

Features are measured per call and only inside the detected call. There are 10: the 11 of version 1 without tonality, which the call type now defines. Duration is now the median length of one call. In version 1 it was the total sound in a clip, which depends on how the clip was cut.

## Benchmark

- **Truth:** the mean over tapes of each tape's median, per species, call type and feature. It is the same for every method.
- **Scale:** the standard deviation between species within a call type, computed once and frozen.
- **Species error:** the mean absolute scaled error over all features of all its call types. The MAE is the mean over species.
- **Leakage:** a tape shared by two species of the same call type is left out for both.
- **Coverage of the site:** whistles and pulsed calls are reconstructed for oceanic dolphin ancestors only, and baleen calls for baleen ancestors only. Beluga, narwhal and Amazon river dolphin stay in the benchmark, because dropping them would make it easier.

## Models

The old method is version 1 unchanged: tape means, Pagel's lambda by REML. Baselines: group mean, nearest relative, body size only, equipment only. Steps a to g are each tested on their own against the old method.

| Step | Change to the old method |
| --- | --- |
| a | Medians per tape, then the mean over tapes. Frequencies and durations were already on a log scale. |
| b | Tape noise added to the covariance, divided by the number of tapes. Its size is fitted by REML. |
| c | Log body length as a covariate (lengths from Slater et al. 2010). |
| d | Estimate pulled toward the group mean. The strength (0, 0.25, 0.5, 0.75, 1) is chosen per feature. |
| e | One value per tape: tree, species, tape, body length and log sample rate. Predictions are made at the average sample rate. |
| f | Predictions averaged over 150 dated trees. |
| g | Weighted average of three parts: the tree with a, b and f, the group mean, and body length alone. Weights are chosen per call type in steps of 0.1. |

Body length has no missing species. There is no PCA in these models: features are predicted one by one, and the predictions do not depend on how inputs are scaled.

**The final model is step g, the blend, whatever its result.** Every setting and weight is chosen inside the training species of each fold.

## Success

Both are needed: a lower MAE than the old method, and a clear win over the group mean and the equipment baseline. Clear means that the 95% bootstrap interval of the paired per-species difference excludes zero.

## Changes after this was written

Made after looking at the data, but before any error was computed:

- **Note rules.** Three patterns were wrong. "Nothing recorded below 40 Hz" was read as no animal. "Porpoise" was the archivist's loose word for the striped dolphin on the tape. Seals were seen, not heard.
- **Truncation test for baleen calls (rule 5).** It reacted to background noise. Energy at the top of the band now also has to be 3 dB above the background, inside the call.
- **Whistle threshold.** Set to 16 dB on porpoise and sperm whale clips, which should hold no whistles, and on the archivist's notes.
