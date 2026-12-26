# Validation

**Version 3 is what the app uses.** Its protocol is in [PROTOCOL_V3.md](PROTOCOL_V3.md) and its results are in `results/v3` and on the Validation page. In short: no new model beat the old method, the goal of 10% less error was missed, and the old method, on better data, beat the group mean on locked tapes (0.68 against 0.88, 9 species). The rest of this page describes version 1.

An ancestral voice cannot be checked. A living one can: hide a species, predict it from the others, compare.

Every table is in [experiments/SUMMARY.md](../experiments/SUMMARY.md), written from the raw result files in the same folder.

## Tests

| Test | Question |
| --- | --- |
| Hidden species | Can a species be predicted from its relatives? |
| Hidden group | And when all its close relatives are hidden too? |
| Shuffled tree | Does the real tree do better than 500 trees with the species names shuffled? |
| Equipment control | How well does it work to ignore biology and average species recorded at similar sample rates? |
| Shared band | Does anything change when only the band every recorder captured is used? |
| Practical limit | How well does half of a species' tapes predict the other half? |

## Rules against leakage

- A hidden species' recordings are never used, and neither is any other recording from the same tapes.
- The scale of the error is computed without the hidden species.
- For the shuffled tree, real and shuffled trees are treated identically. That test uses plain species averages, without removing shared tapes, so its values differ slightly from the main table.

## Measures

**Feature error** is the mean absolute error over 11 features, in units of the spread between species. Root mean square error is stored too. **Profile error** is in decibels. **Embedding similarity** is the cosine between prediction and truth, both relative to the average of the other species. **Coverage** is how often the 80% interval contains the true value.

Two methods are said to differ only when the 95% bootstrap interval of their paired difference, over species, excludes zero.

## Results

Feature error, lower is better:

| Method | All 28 species | 21 toothed whales |
| --- | --- | --- |
| Brownian motion | 0.58 | 0.86 |
| Pagel's lambda | 0.59 | 0.84 |
| Ornstein-Uhlenbeck | 0.60 | 0.85 |
| Distance-weighted average | 0.66 | 0.85 |
| Copy the nearest relative | 0.58 | 0.93 |
| Average of all species | 0.84 | 0.87 |
| Similar equipment (control) | 0.61 | 0.83 |

Predicting a species from half of its own tapes gives 0.49.

**All species.** Pagel's lambda beats the average of all species (difference -0.39 to -0.12). It cannot be told apart from copying the nearest relative or from the equipment control. The real tree beats every shuffled tree (p = 0.002). Much of this is the split between baleen and toothed whales.

**Toothed whales.** No tree method can be told apart from the plain average, the nearest relative or the equipment control. The real tree still does better than shuffled trees, by a small margin (0.835 against 0.873, p = 0.03). So some signal exists, but it is too weak to make good predictions. For embeddings, the same test finds a signal with CLAP (p = 0.03) and BEATs-bio (p = 0.04) but not with AST (p = 0.15).

The embeddings also disagree about equipment. In CLAP, similar equipment predicts a toothed whale better than the tree does (similarity 0.23 against 0.15). In BEATs-bio, which was trained on animal sounds, the order is reversed (0.10 against 0.16). BEATs-bio was trained on this same archive, so neither of its results is valid evidence. All these similarities are low.

**Shared band.** Limiting toothed whales to frequencies all recorders captured does not favour the tree. The equipment control stays level with it.

**Intervals.** The 80% intervals contain the truth 77 to 80% of the time for living species, close to what they claim.

## Sound generator

`scripts/check_generator.py` tests the generator on 48 recordings from tapes it never trained on. Results are in `experiments/generator.json`.

**Does it follow the features it is given?** Partly. Its error against the requested features is 0.98, against 1.25 when the requests are shuffled (p = 0.005). It follows call duration, frequency sweep and dominant frequency best (correlations of 0.61 to 0.67) and temporal modulation worst (0.19).

**Where is it biased?** Its sounds are shorter, narrower in bandwidth and less noisy than the recordings. This is partly intended, since tape noise is removed before training but is still present in the measured features.

**Does it copy?** Not clearly, but the possibility is not excluded. The typical similarity to the closest training call is 0.41 for generated sounds and 0.37 for unseen real recordings. The highest values are 0.78 and 0.66.

## Conclusion

The method's uncertainty is honest, and it recovers the broad contrast between the two suborders. It does not show that the voice of a particular dolphin ancestor can be predicted better than an average toothed whale. Because related species were often recorded with similar equipment, this archive alone cannot separate the two explanations.

What would help: more species, several independent recordists per species, and calibrated modern recorders.
