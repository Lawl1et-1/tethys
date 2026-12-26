# Limitations

**No ancestral voice can be verified.** Nothing preserves the sound of an extinct whale. Hiding living species tests the method, not the ancestors.

**The signal within toothed whales is modest.** In the final test of version 3 the tree beat the group mean over 9 species, clearly for whistles and barely for pulsed calls. Treat dolphin, porpoise and beluga ancestors as loosely constrained.

**Equipment is a confound.** The archive spans decades, and each species was mostly recorded by a few people with particular machines. Grouping species by sample rate predicts toothed-whale sounds about as well as the tree. Restricting the analysis to a band every recorder shared does not remove the problem.

**High frequencies are often missing.** Many recorders stopped far below the range of echolocation clicks. Those bands are marked as missing. Species such as the harbour porpoise, whose main sounds lie above 100 kHz, are represented only by what the tape could hold.

**A recording is not a repertoire.** Up to 60 recordings from a few tapes stand for a whole species. Location, season, behaviour and dialect are not balanced.

**Whistles, clicks and songs are different things.** Call types come from the archivists' notes and are missing for about one recording in eight. The option to use only tonal or pulsed sounds separates them, at the cost of fewer species.

**Learned sounds may not follow the tree.** Many whales and dolphins learn their calls, which can then change much faster than genes.

**The tree is one published tree.** It carries no date ranges, so uncertainty in dates is not included in the intervals. Extinct branches are absent.

**The models are simple.** Gradual drift cannot represent sudden change, and a trait lost by all living descendants leaves no trace. The deepest ancestors, near the split between baleen and toothed whales, are especially doubtful because the two groups make sound with different organs.

**Generated audio adds invention.** The estimate fixes a few averages. The generator fills in everything else from the toothed-whale calls it learned from, including some recording noise. It follows the requested features only loosely, and some sounds may stay close to a training call (see [Validation](VALIDATION.md)). Sound is not generated for baleen ancestors or for the common ancestor of all cetaceans.

**General audio models were not built for whales.** CLAP and AST learned mostly from human sounds, and AST hears nothing above 8 kHz.

**The locked tapes are spent.** They have been scored once. Any later model needs new recordings for a fair final test.

**The whistle detector misses calls.** It found 66% of hand-marked whistles in modern recordings, below the 80% aimed for. The traits rest on the whistles it did find.

**Duration and turns in pitch are not estimated.** They differ as much between tapes of one species as between species. Generated sounds borrow them from living oceanic dolphins.
