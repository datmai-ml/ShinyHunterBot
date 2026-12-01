# ShinyHunterBot

A computer vision bot that shiny-hunts in a Nintendo DS emulator. It walks through wild-encounter
areas on its own, records each encounter's opening animation, and asks a CNN one question: **did
that Pokémon sparkle?** If not, it runs from the battle and keeps going. If so, it stops, beeps,
and leaves the battle open for you to catch it.

Shiny Pokémon appear in 1 of 8,192 encounters, which is about 45 hours of grinding on average.
The bot does the grinding.

<!-- Demo: uncomment once recorded.
<p align="center">
  <a href="https://youtu.be/VIDEO_ID"><img src="docs/demo.gif" width="640" alt="ShinyHunterBot running: encounters scored live, then a shiny detected"></a>
</p>
-->

## Results

The model was tested on **Route 12, a location it never saw during training**: 25 shiny and 25
normal encounters.

| | Original model (one Pokémon, one route) | **Current model (6 locations)** |
|---|---|---|
| Accuracy | 94% | **100% (50/50)** |
| Missed shinies | 0 / 25 | **0 / 25** |
| False alarms | 3 / 25, each scored 1.000 | **0 / 25** |
| Lowest shiny score / highest normal score | 1.000 / 1.000 (overlap) | **0.997 / 0.111** |
| Inference per 60-frame clip | 13 ms | 13 ms |

A false alarm matters for a hunting bot: it stops the hunt for nothing. The original model, trained
on a single Pokémon, was fully confident about three normal Pokémon in a new place. Training across
grass, desert, cave and water areas removed those errors and left a wide gap between the two
classes.

Caveats: this is one held-out location (grass) and 50 clips. 25/25 shinies caught is consistent with
a true miss rate of up to about 12%, so a cave or water test location is the next thing to add.

## How it works

```mermaid
flowchart LR
    A[Walk in grass / cave / water] --> B{Encounter flash?<br/>solid white or black ≥ 0.3 s}
    B -- no --> A
    B -- yes --> C[Wait for the flash to end<br/>+ 1.62 s]
    C --> D[Capture 60 frames<br/>crop the wild Pokémon]
    D --> E[CNN scores every frame<br/>clip score = max over frames]
    E -- "< 0.5" --> F[Run from battle,<br/>wait out the fade]
    F --> A
    E -- "≥ 0.5" --> G[Stop, beep, save the clip]
```

**1. Detecting an encounter.** When a wild battle starts, the screen goes solid: white in grass, on
water and in the desert, fully black in caves. The bot watches the emulator window with `mss` and
counts an encounter once the solid color holds for **0.3 s**. That filter matters in Desert Resort,
where a white blink of a few milliseconds comes right before the real transition.

**2. Timing the capture.** Capture is timed from when the flash **ends**, not when it starts. The
desert's slow fade to white lasts longer than grass's instant flash, so a timer started at the flash
would capture a blank white screen there. I measured both transitions with `flash_timeline.py`
(below). In both measured areas the battle scene is up ~0.3 s after the flash ends, and the shiny
sparkle plays in the next second or so.

**3. Classifying.** Each of the 60 frames is cropped to the wild Pokémon (357×225 px) and scored by
a small CNN (3 conv blocks, then fully connected layers to one sigmoid output). The clip's score is
the **maximum over frames**: a shiny clip only needs a sparkle somewhere, while a normal clip must
be clean everywhere.

**4. Fleeing.** The bot waits out the intro text, picks Run, then waits until the screen has faded
to black **and back** before walking again. In caves the post-battle fade looks exactly like an
encounter flash. If the Run press lands on a text box (Desert Resort's sandstorm message), no fade
follows, and the bot presses Run again.

## Dataset

Clips were collected by the bot itself. A forced-shiny cheat bound to Right Shift in the emulator
produced labeled shiny encounters; walking without it produced normal ones. Each clip is 60 cropped
frames, and every clip is listed in `data/manifest.csv` with its label, split, location and capture
settings.

| Location | Environment | Shiny | Normal | Split |
|---|---|---|---|---|
| Route 5 | grass | 25 | 25 | train / val |
| Pinewheel Forest | grass | 25 | 25 | train / val |
| Desert Resort | desert | 29 | 15 | train / val |
| Chargestone Cave | cave | 25 | 25 | train / val |
| Route 11 | water | 15 | 15 | train / val |
| Humilau | water | 15 | 15 | train / val |
| **Route 12** | grass | 25 | 25 | **test (held out)** |
| **Total** | | **159** | **145** | **304 clips, 18,240 frames** |

**Automated label check.** `check_data.py` counts bright-cyan sparkle pixels in every frame and
subtracts each clip's typical level, so a cyan background like water doesn't count. Across all 304
clips, every shiny clip peaks between **1,023 and 2,835** sparkle pixels and every normal clip at
most **103**, so each label is confirmed independently of the model. The scan also flags clips
captured mid-transition, wrong frame counts and duplicates. The same sparkle count found one desert
clip captured before the battle began (labeled shiny, no sparkle in it), which was removed.

## Training

```bash
python scripts/train.py
```

- **Model:** 3 conv blocks (16 → 32 → 64 channels), then 256 → 128 → 1. 20.2M parameters, almost all
  in the first fully connected layer.
- **Setup:** Adam (lr 1e-3), batches of 4 clips, binary cross-entropy. The checkpoint with the lowest
  validation loss is kept. Training stops after 4 epochs without improvement.
- **Hardware:** AMD Radeon RX 7900 XT through PyTorch's ROCm build, about 70 s per epoch.
- **What happened:** validation peaked at **epoch 2** (100% accuracy, loss 0.043) while training loss
  kept falling, below 0.0001 by epoch 7. That's classic overfitting, which the best-checkpoint saving and early
  stopping handle. The held-out test above is the number that counts.

Each run logs every epoch to `runs/train_<time>.csv`.

## Usage

**Requirements:** Windows, Python 3.10+, an NDS emulator (developed on DeSmuME) and your own legally
obtained copy of Pokémon Black 2. No game files are included.

```bash
pip install -r requirements.txt     # install PyTorch for your GPU first: pytorch.org
```

**1. Point it at your emulator window.** Set `EMULATOR_WINDOW` (screen position and size) and
`ROI_SPARKLE` (the crop around the wild Pokémon) at the top of `scripts/common.py`.

**2. Collect data**, one session per location:

```bash
python scripts/data_collection.py --location route5
python scripts/data_collection.py --location chargestone_cave --location-type cave
python scripts/data_collection.py --location desert_resort --intro-wait 12
python scripts/data_collection.py --location route12 --split test      # held-out location
```

| Option | Default | What it does |
|---|---|---|
| `--location-type` | `grass` | `grass` / `water`: white flash. `cave`: black flash. |
| `--shiny`, `--normal` | 25 each | encounters to collect in each mode |
| `--split` | `auto` | `auto` = 80% train, 20% val; `test` = the whole session held out |
| `--capture-delay` | 1.62 s | from the end of the flash to the first captured frame |
| `--intro-wait` | 11 s | battle intro before pressing Run (add ~1 s for weather text) |

**3. Check, train, evaluate:**

```bash
python scripts/check_data.py --sheets    # flags bad clips; contact sheets in qa/
python scripts/train.py
python scripts/evaluate.py               # on data/test; --split val, --model <file>
```

**4. Hunt:**

```bash
python scripts/hunt.py                                  # real hunt: stops on a shiny
python scripts/hunt.py --location-type cave --intro-wait 11
```

**Measuring the bot live,** without waiting 45 hours for a real shiny:

```bash
python scripts/hunt.py --forced-shiny --no-stop --max-encounters 50   # recall: should catch all 50
python scripts/hunt.py --no-stop --max-encounters 500                 # false alarms on real encounters
```

Every encounter is logged to `hunt_logs/encounters.csv` (shiny probability, inference time,
decision), and each detected clip is saved for inspection.

**Calibrating a new location.** If clips come out blank or early, record one encounter's
transition:

```bash
python scripts/flash_timeline.py --label my_location --location-type cave
```

It prints every flash with its timing and saves each frame. It also saves crops of the moment
capture would start, plus 0.5 s either side, so you can set `--capture-delay` from what you see.

### Stopping safely

The bot holds keys down through DirectInput, so a crash could leave Shift stuck.

- **Esc** stops everything immediately, even while the emulator has focus.
- **Mouse in the top-left corner:** pydirectinput's failsafe.
- **Ctrl+C** in the terminal.

Every way of exiting releases all keys, including the failsafe, whose own check would otherwise
block the key-up calls. If a key is ever stuck: `python scripts/release_keys.py`.

## Project structure

```
scripts/
  common.py           screen capture, encounter detection, walking, fleeing, key safety
  data_collection.py  automated labeled data collection
  dataset.py          clip loading and the preprocessing shared by training and hunting
  model.py            the CNN (per-frame scores, max over frames)
  train.py            training with best-checkpoint saving and early stopping
  evaluate.py         confusion matrix, precision/recall, ROC-AUC, per-location breakdown
  check_data.py       automated label and capture checks
  hunt.py             the live bot
  flash_timeline.py   records an encounter transition to calibrate timing
  release_keys.py     releases any stuck key
```

`data/`, trained weights (`*.pth`), logs and calibration output are not tracked in git.

## Limitations and next steps

- **Live numbers.** The test results above come from saved clips. The live recall and false-alarm
  runs (above) are the next measurement.
- **More held-out environments.** The test set is one grass route. A cave and a water test location
  would show whether the result holds everywhere.
- **A smaller model.** The flattening layer holds 20M of the 20.2M weights, so the model can memorize
  where things sit on screen. Global max pooling would match the "a sparkle anywhere" question,
  shrink the model from 77 MB to under 1 MB, and make it less prone to overfitting.
- **Shiny colors are a shortcut.** A shiny Pokémon also has different colors, so for species seen in
  training the model could rely on color instead of sparkles. Testing on species it never trained on
  is what rules that out.
- **Hard-coded screen geometry.** The window position and crop are fixed pixel values for one
  emulator layout.
- **Escape-blocking abilities** (e.g. Arena Trap) prevent running; the bot warns and keeps walking.
