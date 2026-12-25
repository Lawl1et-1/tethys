# Methodology

## Measuring a recording

Every recording goes through the same steps, whatever the species.

1. **Checks.** Files that are silent, clipped, too short, unreadable or duplicated are rejected, and the reason is stored.
2. **Segment.** The loudest five seconds are used.
3. **Background removal.** Old tapes carry motor hum and ship noise. Each frequency is measured relative to the recording's own steady background. The rule is identical for all species, so it cannot create differences between them.
4. **Features.** Dominant frequency, lower and upper edges (5% and 95% of energy), centroid, bandwidth, rolloff, spectral entropy, tonality, temporal modulation, frequency sweep and active call duration. Frequencies and durations are handled on a log scale.
5. **Profile.** Energy in 64 log-spaced bands from 20 Hz to 20 kHz. Bands the recorder could not capture (above 0.45 times the sample rate) are missing, never zero.
6. **Embeddings.** One vector per recording from each pretrained model, cached on disk.

## From recordings to species

Recordings from one tape are not independent. They are averaged first, then the tapes are averaged, so each tape counts once.

## Reconstruction

Every method predicts the value at one point of the tree from the living species.

| Method | Assumption |
| --- | --- |
| Brownian motion | Traits drift at random. Difference grows with time apart. |
| Pagel's lambda | As above, with a dial from 0 (tree irrelevant) to 1 (pure Brownian), fitted to the data. The default. |
| Ornstein-Uhlenbeck | Traits drift but are pulled back to a preferred value. The strength is fitted. |
| Distance-weighted average | Closer relatives count more. No model of change. |
| Nearest relative | Copy the closest species. |
| Average of all species | Ignore evolution. |

The first three are solved by generalised least squares, with variance and the extra parameter chosen by restricted maximum likelihood over a grid. Embeddings use one shared parameter for all axes, because the axes of a neural embedding have no meaning on their own.

### Uncertainty

Intervals cover 80% and describe an actual animal species at that point of the tree, not only the average trend. This matters: if a feature shows no link with the tree, the average alone would look precise when nothing is known about the ancestor.

Each estimate is also compared with the spread among living species of the same group (toothed or baleen). "Not narrowed" means the reconstruction is no more precise than knowing the group. Such a value should be read as unknown.

Intervals do not include uncertainty in the tree or in its dates.

## Generating a sound

A small conditional diffusion model learns 128 by 128 mel spectrograms of real toothed-whale recordings, given their features and CLAP embedding. Only line-like shapes such as whistles, harmonics and clicks are kept in the training images, because diffuse tape noise would otherwise be learned as voice. Some noise remains, mostly at low frequencies. For an ancestor:

1. it receives the reconstructed features and embedding;
2. it draws 32 spectrograms (8 without a GPU);
3. each is shaped towards the reconstructed profile, by at most 6 dB;
4. each becomes audio through the Griffin-Lim algorithm;
5. the audio is measured with the same code as real recordings;
6. the three closest to the reconstruction are kept, and their remaining error is shown.

A variational autoencoder was tried first. It averaged whistles into a wash of noise and was dropped.

The result is one sound among many that would fit. It is not a prediction of a particular call.
