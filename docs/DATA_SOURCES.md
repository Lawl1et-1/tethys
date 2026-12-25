# Data sources

## Recordings

**Watkins Marine Mammal Sound Database**, Woods Hole Oceanographic Institution (WHOI) and the New Bedford Whaling Museum. The recordings selected here were made between 1951 and 1999.

They are read through the public Hugging Face edition `ivangtorre/watkins-marine-mammal-full-cuts`, which holds 15,248 full cuts with the archive's metadata. Only the needed blocks are read, not the whole dataset.

**Terms.** The dataset card states that rights remain with the original authors and WHOI, and that users must follow the original terms. WHOI's own site was under maintenance when this project was built, so those terms could not be checked at the source. Check them before any use beyond private study. For this reason no recording, and no model trained on them, is included in this repository.

A second edition on Hugging Face requires approval from its owner. It was not used.

### Selection

Species with fewer than 12 usable recordings or fewer than 2 tapes are left out. At most 60 recordings per species and 12 per tape are taken, at random with a fixed seed. Recordings where several species were heard are excluded. The settings are in `configs/default.yaml`.

This gives 1,263 recordings of 28 species (7 baleen, 21 toothed). Two have too low a sample rate, which leaves 1,261.

### Metadata

Missing dates, places and call types stay missing. Call types (tonal, pulsed, mixed) are read from words in the archivist's note and are unknown when the note does not say. A tape is identified by the first five digits of the record number.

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

They are downloaded from Hugging Face on first use, under their own licences.
