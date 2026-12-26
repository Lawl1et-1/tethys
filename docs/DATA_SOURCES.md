# Data sources

## Recordings

**Watkins Marine Mammal Sound Database**, Woods Hole Oceanographic Institution (WHOI) and the New Bedford Whaling Museum. The recordings selected here were made between 1951 and 1999.

They are read through the public Hugging Face edition `ivangtorre/watkins-marine-mammal-full-cuts`, which holds 15,248 full cuts with the archive's metadata. Only the needed blocks are read, not the whole dataset.

**Terms.** The rights remain with the original authors and WHOI. WHOI's page describes the sounds as free for personal or academic use, not commercial use, and says they may not be reposted on other websites. That page was under maintenance when this project was built, so this comes from a search engine's copy of it. The project owner confirmed that WHOI gave permission to publish the recordings here. That permission does not pass to anyone else: ask WHOI before you copy or reuse them. Credit: "Watkins Marine Mammal Sound Database, Woods Hole Oceanographic Institution."

A second edition on Hugging Face requires approval from its owner. It was not used.

### Selection

Species with fewer than 12 usable recordings or fewer than 2 tapes are left out. At most 60 recordings per species and 12 per tape are taken, at random with a fixed seed. Recordings where several species were heard are excluded. The settings are in `configs/default.yaml`.

This gives 1,263 recordings of 28 species (7 baleen, 21 toothed). Two have too low a sample rate, which leaves 1,261.

### Metadata

Missing dates, places and call types stay missing. Call types (tonal, pulsed, mixed) are read from words in the archivist's note and are unknown when the note does not say. A tape is identified by the first five digits of the record number.

## Added in version 3

| What | Source | Terms |
| --- | --- | --- |
| Extra Watkins tapes: 1,476 clips of 10 species for the final test, and 1,658 further cuts of tapes already used | same edition as above | as above |
| Azores Dolphin Whistle Clips, bottlenose and Risso's dolphin | R. Diamant, J. Jerinić, [10.5281/zenodo.23927414](https://doi.org/10.5281/zenodo.23927414) | CC BY 4.0 |
| Eastern Mediterranean Dolphin Whistle Clips, common and bottlenose dolphin | A. Scheinin, Y. Zuriel, R. Diamant, J. Jerinić, [10.5281/zenodo.22649833](https://doi.org/10.5281/zenodo.22649833) | CC BY 4.0 |
| Published call values: 819 values, 74 studies, 23 species with whistles and 8 with pulsed calls | `data/reference/published_calls.csv`, one source per row | numbers only |
| 150 dated trees of living and fossil whales | Lloyd and Slater 2021, Zenodo 4456088 | CC0 |
| Body lengths | Slater et al. 2010, `data/reference/body_length_m.csv` | numbers only |

Every published value was typed from its source and then checked against it: 914 confirmed, 19 sample sizes corrected, 112 rejected. The check is in `results/v3/published_check.md`. Some come through a later review or thesis and are marked `via`.

## Tree

Steeman et al. 2009, *Radiation of extant cetaceans driven by restructuring of the oceans*, Systematic Biology 58(6): 573-585. It covers 87 living species, dated from molecular data. The file is the copy distributed as an example with [BAMM](https://github.com/macroevolution/bamm) and has no date ranges.

Other trees considered:

- McGowen et al. 2020 is newer and would be preferable, but its Dryad files could not be downloaded automatically. To use it, download it by hand and run `scripts/build_tree.py <file>`.
- The Upham et al. 2019 mammal tree was rejected because the version obtained placed some toothed whales among the baleen whales.

## Pretrained models

| Model | Source | Hears up to |
| --- | --- | --- |
| CLAP | `laion/clap-htsat-unfused` | 24 kHz |
| AST | `MIT/ast-finetuned-audioset-10-10-0.4593` | 8 kHz |
| BEATs-bio | Earth Species Project, through `avex` | 8 kHz |

They are downloaded from Hugging Face on first use, under their own licences. BEATs-bio was trained on this same archive, so its results are not independent evidence.
