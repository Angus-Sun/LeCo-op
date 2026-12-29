# Decisions

One line per design decision, with why.

This is just a log of every design decision I decided to make while building this out (so I actually think about my decisions before making them :D)

- Folder layout: flat `lecoop/{watch,learn,plan,data}` package + `scripts/` entry points. Why: simplest to navigate for a solo project, no packaging boilerplate needed.
- Dependency management: pip + `requirements.txt`. Why: standard, zero extra tooling to learn.
- Episode-end detection (`lecoop/watch/detect.py`) uses a brightness threshold on the center crop of the frame. Why: calibrated against real win/death/gameplay screenshots (overlay ~140 brightness vs. ~45 gameplay); simpler and more robust than digging for an undocumented state hook in the game's bundled JS. (Scoped only to forest temple subject to change in future)
- Watch's spawn logic will mix level-entrance spawns with spawn-near-mechanic spawns (toxic pool, switches, doors), instead of always spawning at the entrance. Why: the planner can only avoid a hazard if the world model learned its consequence from data which requires random play to actually encounter that hazard often enough
- Action Encoder uses raw 6-bit input through a Linear layer instead of an embedding table over 64 combos. Why: buttons are structurally independent, not arbitrary categories, and it's fewer parameters for a ~1,200-episode dataset.
- Action Encoder latent_dim = 32 (smaller than the vision encoder's 128). Why: the raw input only carries 6 bits of information (64 possible combos), so a much larger latent would just be wasted capacity compared to a full game frame.
- Action space is `[2, 3]` (up/left/right per player), not `[2, 4]`. Why: confirmed empirically (held each character's "down" for 10 steps and compared frames) that neither character's "down" does anything in forest temple, so it's dropped instead of kept as a dead 4th button.
- Watch policy uses sticky random actions: hold a sampled action combo for a random 10-40 steps before resampling, with the whole `[2,3]` action vector sticking together rather than each button resampled independently.
- Vision Encoder: 3 conv layers (channels 3->32->64->128, kernel 4, stride 2, padding 1) + ReLU, flatten, then a Linear layer down to a 128-dim frame latent. Why: stacking convs grows the receptive field so later layers can detect higher-level patterns (character shapes, hazards) that one shallow layer structurally can't see at all.
- Training Dataset precomputes every valid `(episode, start_index)` window once and uses that as its index list, letting `DataLoader(shuffle=True)` reshuffle per epoch. Why: standard PyTorch pattern, guarantees even coverage across windows regardless of episode length, instead of risking uneven random sampling.
- Episodes shorter than `NUM_FRAMES + 1` frames are skipped entirely, not padded. Why: can't form a full training window from them; only a small fraction of episodes are this short, and padding would introduce fake, non-physical transitions into training.