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
  generation/             mel images, network, voice selection
  dataset.py              recordings to species averages
  service.py              what the app can ask for
backend/                  FastAPI routes and background jobs
frontend/                 React app
experiments/              raw results of every validation run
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

## Choices

**Partial downloads.** The archive edition is several gigabytes of Parquet. The scripts read the metadata first, choose recordings, then fetch only the blocks that hold them.

**One place for hiding.** All hold-out logic is in `validation/holdout.py`. Hiding a species removes every tape it appears on from all evidence. A test corrupts the hidden tapes and checks that the prediction does not move.

**Jobs.** Reconstruction, validation and generation run as background jobs. The app shows the stages the server reports with their real durations.

**Results come from files.** The Validation page computes its sentences from the files in `experiments/`. A method is said to beat another only when the 95% interval of the paired difference excludes zero.

**Low memory.** The generator is small enough to train in half an hour, using about 1 GB of GPU memory. The app itself runs without a GPU.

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
| `GET /api/jobs/{id}` | stages, result or error |

## Extending

- **Embedding model:** add a class with `key`, `label`, `sample_rate` and `embed` to `audio_embeddings/models.py`.
- **Reconstruction method:** add it to `METHODS` in `reconstruction/methods.py`. Validation includes it automatically.
- **Tree:** `scripts/build_tree.py <file>` accepts Newick.
