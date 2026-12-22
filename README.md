# WSL_Programmatic_WeaSEL (S validation failed - help wanted)

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `not_applicable (label model)` |
| Learning paradigm (method) | weakly_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **fail**, seed repeats 0/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

> **Status: S validation failed.** In our short first-pass check this model did not converge, or did not beat
> the trivial reference below. The code and the result are published so that the attempt is visible; this is
> not yet a working reference implementation.

## What failed

- Verdict: **fail** - no loss decrease
- test accuracy (binary): **0.7196** (reference: 0.7272)
- Training loss, first 10 % -> last 10 % of steps: 1.15852 -> 1.13108
- Our setup is a small, simplified benchmark with a fixed budget and no tuning (see the docstring of the
  script in `code/`), so the cause may be our simplification rather than the method.

## Help wanted: making it converge

Have you trained this model successfully, or can you see what our setup is missing? We would be glad to hear
from you. Please open an **issue** or a **pull request** with:

- the settings (learning rate, schedule, batch size, number of steps) or code changes that made it converge,
- the data you used and the result you obtained,
- any known pitfalls of the method.

Contributions that reach a pass will be credited in this README.

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36 Fashion crops, ResNet-18 features, 10 synthetic labelling functions |
| Verdict | **fail** - no loss decrease |
| Metric | test accuracy (binary) = **0.7196** (reference: chance / trivial baseline = 0.7272) |
| Training loss, first 10 % → last 10 % | 1.15852 → 1.13108 |
| Compute | 0.001 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 0/4 pass |

![training loss](results/curve.png)

## Notes

WeaSEL (Cachay et al. 2021): encoder MLP on [LF votes, features] -> softmax LF weights (temperature 1/sqrt(10)) -> soft labels; end model MLP; symmetric cross entropy, each side with a stop-gradient; 7333 unlabelled / 1851 test crops; given LFs: coverage 0.47, accuracies 0.44-0.81; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/wsl_prog.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/wsl_prog.py --model weasel
python - <<'EOF'
import json; print(json.load(open("runs/wsl_weasel/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
