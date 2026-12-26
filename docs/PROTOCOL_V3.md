# Version 3 protocol: toothed whales

Written on 26 December 2026, before the extra tapes were downloaded and before any version 3 model was fitted.

## Goal

A model for hidden toothed-whale species whose mean absolute error (MAE) is at least 10% below the old method on the same data, with the 95% interval of the paired difference below zero. If either part fails, the result is reported as a miss.

## Data

| Part | What | Used for |
| --- | --- | --- |
| Unlocked tapes | Watkins tapes already used in versions 1 and 2, with any further cuts of the same tapes that arrive in the same download | measuring, fitting, choosing |
| Modern sets | Zenodo 23927414 (Azores) and 22649833 (eastern Mediterranean) | fitting, and checking the detector against whistles marked by hand |
| Published table | means, SDs, sample sizes and bandwidth from papers | fitting |
| **Locked tapes** | every Watkins tape of a toothed species that was never used before | the final test, once |

A locked tape is thrown out if:

1. its number matches a tape used before, for any species;
2. any of its clips matches the audio of an unlocked clip;
3. it has the same species, day and place as an unlocked tape;
4. more than one species is named in the clip (only that clip is dropped).

Species that only click in the narrow high band (porpoises, *Cephalorhynchus*) and the sperm whale make no whistles, so they are never scored. This is a physical reason.

The locked audio is listed with checksums. Its features are measured once, by the frozen detector, and the script prints counts only. The loader refuses to open them until the winner is committed. The final script refuses to run twice.

## Traits

- Whistles: minimum, maximum, start and end frequency, frequency range, duration, inflection points.
- Pulsed calls: pulse rate and peak frequency.

Each tape gives one value per trait: the quality-weighted mean over its calls in natural units, then log2 (log2 of one plus the mean for inflection points). Papers report arithmetic means, so both sources use the same statistic. A contour that touches the top of the band the file really holds has a censored maximum, range, and any end that touches. A tape mean with some censored calls is estimated by a censored normal fit. If more than half of the calls are censored the value is a lower bound: missing for the simple models, a bound for the full model.

**Repeatability rule.** The share of variance between species is estimated by REML on unlocked Watkins tapes of species with at least two tapes. A trait below **0.20** for a single tape is dropped. No other trait is dropped.

## Detector rules, fixed before any prediction error

- Harbour porpoise and sperm whale clips are the negative controls. Tapes are split in two halves by tape number (even, odd). Only the even half is used to tune.
- Target: at most 5% of clips in the odd half give a whistle.
- Recall is measured on the hand-marked modern clips. Target: at least 80%.
- If both cannot be met, the false-positive target wins and the recall is reported.
- The detector is frozen by commit before the locked tapes are measured. It is not changed after the first prediction error is seen.

## Published values

- Only numbers read in a source that can be cited, with the table or page. Nothing is estimated from a figure or guessed.
- Needs a mean and a sample size of at least 10 calls. A missing SD stays missing.
- A value quoted through a review is marked as such. If the same study appears twice, the primary paper is kept.
- If the stated bandwidth is below the mean maximum plus one SD, maximum and range are treated as censored.
- Each study counts like one tape in the simple models.

## Hiding a species

When a species is hidden, everything about it is hidden: tapes, modern clips and published values. Tapes with several species are never used. Source shifts, scaling and every setting are computed again without it.

For the simple models, the shift between published and measured values is the mean difference over species that have both, without the hidden one, and only if at least three such species exist. All candidates, the old method included, get the same shifted data.

## Error

- Truth when choosing: the mean over a species' unlocked Watkins tapes.
- Truth in the final test: the mean over its locked tapes.
- A species is scored for a call type if it has at least 5 detected calls, and for a trait if at least 3 values exist.
- Errors are divided by the between-species SD of the unlocked truth. This scale is frozen before the final test.
- MAE: mean over traits within a species, then mean over species. Whistles and pulsed calls are also reported apart.
- Intervals of paired differences: the t interval over species is the main one, because there are few species. A bootstrap interval and an exact sign-flip test are reported next to it.

## Candidates

There are six, and none will be added.

1. **Old method.** Pagel's lambda on the version 1 tree, equal weight for every species.
2. **Step b.** The old method plus tape noise.
3. **b + trees.** Step b averaged over the 150 dated trees.
4. **b + trees + body length.**
5. **Full model.** A Bayesian hierarchical model: tape-level data, tape noise and standard errors, correlated traits with a strongly shrunk covariance, a learned balance between tree and group mean for each trait, a strongly regularised body-length effect, source and equipment as nuisance terms, and a sum over the 150 trees.
6. **Average** of candidates 3, 4 and 5.

The full model must first recover known values on simulated data. Its priors are fixed in code before it sees real data.

## Choosing

Nested leave-one-species-out on unlocked data. Take the lowest MAE. Then take the simplest candidate whose mean paired difference from it is within one standard error of that difference. Order from simple to complex: 1, 2, 3, 4, 6, 5. The winner is committed alone, before the final test.

An ablation separates better data from the better model: old and winning model, each on unlocked tapes only, with modern sets, and with published values too.

## Final test, once

Old method against the winner on the locked tapes, both fitted on unlocked data only. Reported:

- MAE, paired difference with interval, number of species;
- share of the reachable gain: (group mean - model) / (group mean - ceiling). The ceiling is the error a perfect model would still make, computed from the tape-to-tape variance of the unlocked tapes and the number of locked tapes;
- tree, equipment, and both together;
- 5,000 permutations of species within groups (oceanic dolphins, other toothed whales). If the winner contains the full model, the tree-averaged model stands in for it, because refitting it 5,000 times is not feasible;
- the same models on contours found in background noise;
- coverage and width of the 50, 80 and 95% intervals.

Nothing is retuned afterwards. If the winner loses, the app keeps the old method on the improved data.

## Changes after this was written

All were made before any model was fitted to real data or any prediction error was computed.

- **Shared tapes stay, but are hidden whole.** The text above says tapes with several species are never used. That would throw away recordings for no reason. Instead, when a species is hidden, every tape it shares is hidden for all species.
- **A tape needs at least 3 calls** of a type to count. A mean over one or two calls says little about a tape.
- **Negative controls.** Harbour porpoise tape 61074 holds clear dolphin whistles on its spectrogram, and so do sperm whale clips whose note names dolphin whistles. Playback of artificial tones is also present in two clips. Both rates, with and without these clips, are reported.
- **The dated tree is drawn uniformly** at each step of the full model, so all 150 count the same.
- **Body length.** Five toothed species of the tree have no length in the source used (Slater et al. 2010). They take the length of their closest relative that has one.
- **Copies are confirmed on the waveform.** A stricter overlap search also slides excerpts along longer clips. It compares loudness curves, which can match by chance, so a pair counts as a copy only if the waveforms correlate above 0.5 as well. Every pair found was below 0.11.
- **Renamed species and modern days** are now included in the list of shared tapes. A code review found that both were missed.
- **Intervals** are compared with a truth that is itself a mean over a few tapes, so tape noise is added to every model's interval before coverage is counted. MAE is not affected.
- **Full model.** The review showed that values cut by the file's band were sampled badly: the chain hardly moved from the limit. They are now drawn with the true value integrated out. The prior on correlations was weaker than "strongly shrunk" (prior SD 0.38), so it was tightened to 0.22. The simulation now also holds cut values, modern recordings, an equipment effect and call noise.
- **Published values.** Studies that share animals count as one study (Oswald 2003, 2004 and 2007; Peng 2026 and Fu 2025). Values without a printed sample size are left out, which removes most rows of the May-Collado et al. (2007) review. Mean fundamental frequency is not accepted as a pulse rate.
