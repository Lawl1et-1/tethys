# Night log, 26 December 2026

## Rules for the night

- The new model goes live only if, on the locked tapes, its toothed-whale MAE is lower than the old method's and the whole 95% interval of the paired difference is in its favour. Same data, same scales.
- Otherwise the old method stays, on the improved data, and the Validation page says so.
- The final test runs once. No retuning afterwards.
- Both versions stay behind a config switch.
- A step that fails twice, or takes more than twice its estimate, is saved, logged and left.
- If the modelling is not finished by 05:00 it continues in the background and the ocean starts. Frame rates are measured once heavy jobs are done.
- One commit per step. At least 10 GB free on C: and D:. Only files made or downloaded by this project are deleted. No push, no publishing, no purchases, no system settings.
- At the end: all tests, every page and control, the app left running, `MORNING_SUMMARY.md` in simple French.

## Log

- 00:20 Protocol and six candidates committed (`aeaf520`) before any fitting.
- 00:35 Moved a 347 MB audio model from C: to `D:\cache\esp`. `ESP_CACHE_HOME` must point there.
- 00:45 Harbour porpoise tape 61074, a negative control, holds clear dolphin whistles on the spectrogram. It is left out of the false-alarm rate, and both rates are reported.
- 00:50 Detector rule chosen on the even half of the control tapes: at least 0.1 s, 11 dB and 80% of frames. Odd half, sperm whales: 5 of 31 clips give a whistle. Two of these name dolphin whistles in their note and two hold artificial playback tones; that leaves 1 of 27.
- 00:50 Recall on the hand-marked modern clips is about 67%, below the 80% target. Most of the missed whistles are faint. As the protocol says, the false-alarm target wins.
- 00:55 Full model checked on 24 simulated data sets: intervals of 50, 80 and 95% cover 50, 79 and 93% of hidden species. The balance between tree and mean is recovered only roughly (correlation 0.40). Error in simulation: full model 0.652, old method 0.676, group mean 0.677. Large gains are not expected.
- 00:56 Download complete, on D: 1,476 locked clips (26 tapes, 10 species) and 1,658 further cuts of tapes already used.
- 00:56 Final detector: sperm whale clips with a whistle, even half 1 of 29, odd half 3 of 31. Two of those three name dolphin whistles in their note, so 1 of 29 is a real false alarm (target 5% met). Porpoise tapes other than 61074: 0 of 14. A whistle is found in 87% of clips whose note says whistle, and in 759 of 1,142 hand-marked modern clips (66%, target 80% missed). Detector frozen here.
- 00:57 Overlap check: no shared tape number, no matching audio. Killer whale tape 64023 has the same day and place as an old tape, so it is thrown out, with one clip that is an exact copy of another.
- 01:00 Locked tapes measured once, blind. Only call counts were printed. Enough calls to score: 9 species (8 for whistles). The file is read-only and its checksum is in `results/v3/locked_features.sha256`.
- 01:05 Repeatability between tapes of a species, before any prediction error: whistle minimum 0.54, maximum 0.60, start 0.55, end 0.60, range 0.56, pulse rate 0.71, pulsed peak 0.64. Whistle duration (0.01) and inflections (0.17) fall below 0.20 and are dropped, as the protocol says. 19 species have whistles to score and 16 have pulsed calls.
- 01:15 An independent code review found two leaks before any fit: tape 58021 stayed visible because *Delphinus bairdii* had been renamed, and the one modern day with two species was not hidden. Both fixed. It also led to a stricter overlap search: 29 loudness matches, none a copy (waveform correlation at most 0.11).
- 01:20 New call-based generator against the first one, on tapes neither heard, one draw each. Whistles: a call is found in 100% of new sounds and 74% of old ones, error 0.26 SD against 1.36 (difference -1.10, 95% interval -1.69 to -0.52, 11 tapes). Pulsed calls: found in 97% and 81%, error 1.08 against 1.74 (difference -0.67, interval -1.36 to 0.03, 12 tapes). It is no worse, so it is kept. Part of the gain is by construction: whistles come from an oscillator that follows the requested frequency.
- 01:20 The final test script was rehearsed from start to end on unlocked calls with shuffled species names.
- 01:25 Whale models. The brief says to show the options if none is good enough. One is: "Game-ready Humpback Whale" by Allie2k (CC BY 4.0, Sketchfab). Second: "ORCA" by Cenker Turhan (CC BY, version not stated by the site). Other candidates and renders stay in `D:/cache/tmp/av/whales/`.
- 01:27 Full model repaired after review (sampling of cut values, correlation prior) and checked again on 36 harder simulated data sets: hidden species covered at 51, 79 and 94% for 50, 80 and 95% intervals. Error 0.660 against 0.673 for the old method and 0.681 for the group mean. The balance between tree and mean is still recovered only roughly (correlation 0.36, 80% intervals cover 67%).
- 01:33 Published values collected and checked line by line against their sources: 914 rows confirmed, 19 sample sizes corrected, 112 rejected. After the protocol's rules, see `results/v3/published_import.txt`. No mean or SD was invented or guessed.
- 01:34 Selection started on unlocked data.
- 01:40 Selection finished (105 jobs, 233 s). Winner by the written rule: **the old method**. Lowest error was the old method with tape noise and 150 trees (0.6006), against 0.6007 for the old method: a tie. The full Bayesian model was worse (0.648). No candidate was promoted instead. Improved data lowered the old method's own error from 0.625 to 0.601.
- Before 01:40 Final script rehearsed for the case "old method wins" on shuffled unlocked data. Only the size of the permutation batches changed, for speed (commit d946041, before the final test started). The noise-only control covers whistle traits only: background noise gives no pulse rate.
- 01:45 Final test run once on the locked tapes (5 min). Selected model = old method, so there is no new model to put in the app. **Goal missed.** Old method MAE 0.677, group mean 0.882, difference -0.205 (95% -0.355 to -0.055), 9 species. Within-group shuffles: p = 0.007. Reachable error 0.416.
- The script also scored the five candidates that were not selected. One of them, tape noise + 150 trees + body length, had a lower error on the locked tapes (0.610). It was not selected on the working data (0.605 against 0.601), so it is **not** used: taking it now would be choosing with the answers in hand. It would need new tapes to be tested fairly. The locked tapes are now spent.
- 01:46 Ancestors estimated from all data, the locked tapes now included: 22 for whistles, 19 for pulsed calls. Baleen ancestors removed, and the app says why.
- 02:00 Sound generation: a whistle takes about 1.4 s and a pulsed call about 1.9 s, against 13.9 s before. The generator runs in its own process with real progress, and Cancel answers within half a second. Half precision was tested and is slower here, so it is not used.
- 02:00 Frame rates in Chrome with the graphics card, window not visible, 1920 x 1080: Home 60, data pages 30. The ocean first made generation 8% slower, because it eased to a stop too slowly. After the fix: 1.34 s with the ocean, 1.37 s without (30 sounds each), so no measurable cost.
- 02:05 The orca model was removed from the app: its licence version could not be confirmed and it was not used.
- 02:10 The four measuring helpers loaded PyTorch for nothing. Without it the server needs about 4 GB instead of 8.6 GB.
- 02:28 Browser tabs seemed to crash during the click tests. The cause was the test script's own time limit, which closes its browser. The app never crashed.
- 02:30 The click test found two points of the small tree that could not be clicked, hidden under a neighbour's click area. Fixed.
- 10:35 The computer restarted, which stopped the app. It was started again.
- 10:50 Last fixes: Listening offered pulsed calls for four ancestors that have no estimate for them, and left out one ancestor that has only pulsed calls. Points without an estimate now say why when clicked.
- 11:25 The review by three readers and one sceptic ended: 40 points, all confirmed, all fixed. None changes the choice of model. The main ones: texts mentioned only one of four unselected models that scored slightly lower; the gain from better data is not certain; pulsed calls are not better than the group mean; the generator now restarts by itself after a crash.
- 11:30 New ocean on branch `ocean-documentary`. Route A (real time) chosen over route B (Blender 5.2.6, film): as real, never repeats, 60 frames a second. Stills and clips in `docs/media/ocean`.
- 11:36 Two rounds of comparison with real humpback photos and film (NOAA, Wikimedia Commons). Round 1: far whales invisible, whales washed out, surface too blurry. Round 2: hot highlights on the flukes, light changing too fast, particles too faint. All six fixed.
- 18:20 A school of small silver fish joins the ocean on Home. Checked by comparing pictures with and without it: in 439 frames at four window sizes, no fish touched a word or the menu.
- 18:35 Full HD ran below 60 frames a second, with or without the fish. Cause: the depth map was converted on every frame for the light shafts. The distance now travels in the picture's alpha channel. Time per frame at full HD fell from 16.7 to 13.7 ms.
- 18:50 Correction: every ocean speed noted before this line was measured on the built-in Intel UHD chip, which Chrome picks by default on this laptop, and not on the GTX 1660 Ti as the README said. Both were measured again.

## Orca pod

Three to five orcas now pass on Home, in turn with the humpback: always a grown male, plus females and young. Speed 2.4 to 2.8 m/s, against 1.35 to 2.4 for the humpback.

| Check | Result |
| --- | --- |
| Passes that touch the words (5 orcas, 70 passes a size) | 0 at 1440x860, 1920x1080 and 1009x768; 2 at 1280x640 |
| Humpback visible during a pod pass | never |
| Frames a second, GTX 1660 Ti, before and now | 56.8 and 56.8 at 1009x768; 56.8 and 55.6 at 1920x1080 |
| Frames a second, Intel UHD, before and now | 55.7 and 56.7 at 1009x768; 51.5 and 51.6 at 1920x1080 |

"Before" is a humpback pass without orcas in the code. The files add 0.4 MB and load after the first picture. With reduced motion the page keeps its still picture of the humpback.

## French, instant ocean, softer light

| Check | Before | Now |
| --- | --- | --- |
| Live ocean visible, 20 Mbit/s | 5.3 s | 2.1 s, over a still picture shown at once |
| Live ocean visible, 4 Mbit/s | 15.2 s | 3.1 s, over a still picture shown at once |
| Whale surface texture | 3.6 MB | 0.75 MB (half the size in pixels) |
| Brightness of Home, same moment | 1 | 0.81 |
| Frames a second at 1920x1080, GTX 1660 Ti / Intel UHD | 60 / 48 | 60 / 52 |

Animals against the words, 24 passes of each of 5 kinds per window size: 0 of 600 touched a word at 1009x768, 1280x640, 1366x768, 1440x860 and 1920x1080. In a tall 820x1100 window, 9 of 120 touched the title or subtitle.
