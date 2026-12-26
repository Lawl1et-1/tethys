# Architecture

```
configs/default.yaml      every setting
scripts/                  one command per pipeline step
src/ancestral/
  ingestion/              remote catalogue, selection, partial download
  preprocessing/          loading, checks, segment, resampling
  acoustic_features/      features and spectral profile
  audio_embeddings/       CLAP, AST, BEATs-bio behind one interface
  phylogeny/              dated tree, ancestors, distances
  reconstruction/         all methods, one function
  validation/             hidden species, hidden groups, controls
  generation/             version 1: mel images, network, voice selection
                          version 3: tracks.py (network), speak.py (drawing),
                          hear.py (measuring), worker.py (separate process)
  v3/                     version 3: detector, units, models, final test guard,
                          ancestor estimates, serve.py (what the app reads)
  dataset.py              recordings to species averages
  service.py              what the app can ask for
backend/                  FastAPI routes and background jobs
frontend/                 React app
experiments/              raw results of version 1
results/v3/               raw results of version 3
tests/                    synthetic data only
```

## Flow

```
archive -> catalog.parquet -> selection.parquet -> raw/*.wav -> features.parquet
your CSV ---------------------> added.parquet ---^               embeddings/*.npz
                                                                       |
                       tree --------------------------> reconstruction, validation
                                                                       |
                                                 generator -> audio    app
```

Each step reads files and writes files, so any step can be rerun alone.

Version 3 has its own path. Each step is a script in `scripts/v3_*.py`:

```
tapes, modern clips, published table -> calls -> selection.json -> winner.json (committed)
locked tapes -> calls, sealed ---------------------------------------> final.json, once
everything ----------------------------------------------------------> ancestors.json -> app
```

## Choices

**Two versions.** `reconstruction.version` in the config chooses 3 or 1. With 3 the app reads `results/v3/ancestors.json`, made in advance, so an estimate is instant. With `toothed_model: auto` it uses whatever `final.json` allows.

**The final test guards itself.** The loader refuses to open the locked features until the winner is committed, and the script refuses to run twice.

**Sound has its own process.** The generator stays loaded on the GPU, away from the web server, with four helpers that only measure. The helpers never load PyTorch, which keeps each at about 0.14 GB instead of 1.3 GB. The process reports each finished step, stops between steps when asked, remembers the last 40 results, and quits when the server does. Half precision was tested: same sound, but slower on a network this small, so it is not used.

**One ocean.** A single WebGL canvas sits behind every page and survives navigation. It loads after the page, draws at 60 frames a second on Home and 30 elsewhere, and stops while a sound is being made or the tab is hidden. When frames run late it first drops particles and light samples; it never draws below the size of the page. The waves are computed once per frame and shared by the surface, the light shafts and the light on the whale. Whales follow planned passes (far, medium, close, mother and calf) with 10 to 18 seconds of open water between them. A school of 640 small fish, one instanced mesh moved entirely by its shader, drifts in during some of these gaps and opens around the whale when it swims through. The scene measures where the words of Home are, and the shader leads every fish around them; on other pages the school is hidden. A pre-rendered Blender film was tried and rejected: it looked no more real, repeated itself, and one minute would have taken about half a day to render. Both trials are in `docs/media/ocean`. Phones, weak machines and visitors who prefer less motion get a still picture.

**Partial downloads.** The archive edition is several gigabytes of Parquet. The scripts read the metadata first, choose recordings, then fetch only the blocks that hold them.

**One place for hiding.** In version 1, all hold-out logic is in `validation/holdout.py`. In version 3 it is in the training split of `scripts/v3_select.py` and `scripts/v3_final.py`, and the models in `v3/models.py` and `v3/bayes.py` refuse to run if the hidden species is in the training data. Hiding a species removes every tape it appears on from all evidence. A test corrupts the hidden tapes and checks that the prediction does not move.

**Jobs.** Reconstruction, validation and generation run as background jobs. The app shows the stages the server reports with their real durations.

**Results come from files.** The Validation page computes its sentences from the files in `results/v3/` and `experiments/`. A method is said to beat another only when the 95% interval of the paired difference excludes zero.

**Low memory.** The first generator is small enough to train in half an hour, using about 1 GB of GPU memory. The app itself runs without a GPU.

## Interface

| Route | Purpose |
| --- | --- |
| `GET /api/status` | counts, features, models, species |
| `GET /api/tree` | nodes with ages and coverage |
| `GET /api/recordings` | recordings, filtered by species and call |
| `GET /api/recordings/{id}`, `/audio` | measurements, spectrogram, sound |
| `GET /api/species/{name}` | species averages |
| `GET /api/embeddings/{model}` | map of recordings |
| `GET /api/experiments` | stored validation results |
| `POST /api/reconstruct`, `/generate`, `/validate` | start a job |
| `GET /api/jobs/{id}` | stages, progress, result or error |
| `POST /api/jobs/{id}/cancel` | stop a job |

## The public website

`scripts/build_static.py` builds a version with no server. It asks the running app for every answer and saves it as a file: recording views, estimates, validations and six random draws of each generated voice. Recordings become 48 kHz MP3 files of at most 60 seconds, made with the same steps as the app. With `VITE_STATIC=1` the frontend reads those files in place of the API and adds the Archive page.

## Extending

- **Embedding model:** add a class with `key`, `label`, `sample_rate` and `embed` to `audio_embeddings/models.py`.
- **Reconstruction method:** add it to `METHODS` in `reconstruction/methods.py`. Validation includes it automatically.
- **Tree:** `scripts/build_tree.py <file>` accepts Newick.

## Languages

The pages are written in English. French lives in one file, `frontend/src/i18n/fr.txt`, one sentence per line. The JSX runtime in `frontend/src/i18n/jsx` looks up every visible text as it is drawn, so pages need no special code. A text without a French line stays in English and is listed in `window.__untranslated`. Anything marked `lang="en"`, such as the archivists' notes and places, is never translated. The choice is kept in the browser.

## How the ocean appears

1. `index.html` shows a still picture of the first frame, before any script runs. A tiny version of it is inside the page itself.
2. The live water starts from that same frame and fades in over it. It needs no files besides its code.
3. The whale's files load, and she swims in from outside the picture. The orcas load after her, then the fish.

If the look of the water changes, record `first.webp`, `first-tall.webp`, `still.webp` and `still-tall.webp` again. On Home, many paths are tried for each animal, and the first one that hides no word is taken.
