# Sanitized but still linkable

Code and [checkpoints](https://huggingface.co/minhmoi2103/sanitized-but-linkable) for *Sanitized but still linkable:
patient re-identification in chest radiographs under stronger verifiers and adaptive attackers* (Tran, Tran, Nguyen and
Vu, 2026).

## Setup

```bash
pip install -r requirements.txt
hf download minhmoi2103/sanitized-but-linkable --local-dir weights
```

Get the images from [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) and
[CheXpert](https://doi.org/10.71718/y7pj-4v93).

## Run

```bash
python score.py nih /path/to/ChestX-ray14/images
python score.py chexpert /path/to/CheXpert-v1.0
```

Each row gives AUC and the percentage of same-patient pairs linked at 1% and 0.1% false-positive rate, averaged over
three training runs. Use `--only inverted/reference` to score some rows only.

| Attack | What is compared with the raw reference |
|---|---|
| `raw` | raw query |
| `direct` | 8-bit release |
| `inverted`, `inverted_wide` | 8-bit release after the standard or the wide inverter |

On NIH, the paper's direct comparison uses releases before 8-bit rounding, so `direct` differs slightly from it.

## Acknowledgement

Built on [PriCheXy-Net](https://github.com/kaipackhaeuser/PriCheXy-Net) (`networks/` is taken from it) and released
under the same license, GPL-3.0.
