# Methodology

The app uses version 3. Version 1 stays behind a config switch and is described in the second half. The rules of version 3, written before any fit, are in [PROTOCOL_V3.md](PROTOCOL_V3.md).

# Version 3, toothed whales

## Measuring a call

A detector follows each call through time instead of describing a whole recording.

- **Whistles:** lowest, highest, start and end frequency, and frequency range.
- **Pulsed calls:** pulses per second and loudest frequency.
- **Dropped:** duration and turns in pitch. Two tapes of one species differ as much on them as two species do (agreement 0.01 and 0.17, against a limit of 0.20 set in advance).

Porpoises and sperm whales do not whistle, so their recordings show how often the detector is wrong: 1 clip in 29 for sperm whales once two clips with noted dolphins are set aside. The price is missed whistles: it finds 66% of those marked by hand in modern recordings.

A whistle that touches the top of what the recorder could hold is marked as cut, not taken at face value.

## From calls to species

One tape, one day of modern recording or one published study counts as one unit. A species value is the mean of its units. Published values are shifted by the average gap between published and measured values, worked out without the hidden species.

## From species to ancestors

The method in use is Pagel's lambda, solved by generalised least squares on the dated tree of Steeman et al. 2009. Whistles and pulsed calls are fitted apart. An ancestor is one more point on the tree, placed at the common ancestor of its living descendants. It gets an estimate only when living species with usable values exist on both sides of the split.

Intervals cover 80% and describe a species living at that point of the tree. They do not include uncertainty in the tree or its dates. "Not narrowed" means the estimate is no more precise than the spread among living species.

Five other models were compared with it: with tape noise, averaged over 150 dated trees, with body length, a hierarchical Bayesian model, and an average of three. None was clearly better on hidden species, so the simplest was kept.

## Generating a sound

A small diffusion model draws one call as a set of tracks over time: pitch and loudness for a whistle, pulse rate and loudness in 24 bands for a pulsed call. An oscillator or filtered pulses then turn the tracks into sound. For each request:

1. 32 calls are drawn for the estimated traits;
2. each is measured with the detector used on real recordings, after a faint noise floor is added;
3. the three closest to the estimate are kept, and their remaining error is shown.

Duration and turns in pitch are borrowed from living oceanic dolphins, because the tree says nothing about them. Part of the good fit is by construction: an oscillator goes where it is told. Matching the numbers does not make a sound realistic.

# Version 1, kept behind the switch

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
