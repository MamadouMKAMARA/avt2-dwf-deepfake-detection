# AVT²-DWF, reimplemented and stress-tested

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An audio-visual deepfake detector, rebuilt from scratch in PyTorch from
[AVT²-DWF (Wang et al., 2024)](https://arxiv.org/abs/2403.14974).

**My first result was 0.998 AUC on held-out speakers. Part of it came from file formats: real and fake
clips were not stored the same way. After retraining on comparable formats, the average is 0.88 over
three seeds (0.77 to 0.95).** On another dataset, the original model falls to 0.587, close to chance.
This repo is mostly about those gaps: how evaluation choices can make a detector look solved when it
isn't.

I started this as my second-year AI project at engineering school (June 2026), then continued on my own: the
file-format test, the retraining and the confidence intervals date from December 2026.

## The problem

A deepfake can alter the face, the voice, or both. AVT²-DWF encodes 30 video frames and the audio
with two Transformers, then weighs the two signals for each clip with a module called Dynamic Weight
Fusion (DWF). The hard part is not detecting fakes from a known dataset. It is detecting fakes made
by a method the model has never seen.

## What I found

| Model | Scored on | Split | AUC |
|---|---|---|---:|
| Small (20 M parameters), from scratch | DF-TIMIT, validation | random, speakers shared | 0.902 |
| Same model, same seed | DF-TIMIT, validation | grouped by speaker | 0.632 |
| Paper-size (136 M), ImageNet backbone frozen | DF-TIMIT, test | grouped by speaker | 0.858 |
| Paper-size, ImageNet backbone fine-tuned | DF-TIMIT, test, original formats | grouped by speaker | 0.998 |
| Same weights, no retraining | DF-TIMIT, test, all clips re-encoded | grouped by speaker | 0.748 |
| Same weights, no retraining | DFDC, about 290 clips | other dataset | 0.587 |
| **Same recipe, retrained on aligned formats** | DF-TIMIT, test, aligned formats | grouped by speaker, 3 seeds | **0.882** (0.771 to 0.947) |

1. **The split was doing the work.** With the same speakers in training and validation, the small
   model reached 0.902. Keeping speakers apart dropped it to 0.632, and to 0.556 on the test set, close
   to chance. That gap of 0.27 AUC in validation suggests a model recognising people more than fakes.
2. **Pretraining made the difference.** From scratch, the paper-size model did not learn on this
   little data. Starting from ImageNet weights took it to 0.858, then 0.998 with fine-tuning. Both
   scores were measured on the original formats, so they benefit from the shortcut below.
3. **The file format was a shortcut.** In DF-TIMIT, real clips are JPEG sequences and fakes are H.264
   videos. Re-encoding every test clip the same way (H.264, CRF 23) dropped the 0.998 model to 0.748
   (95% interval 0.615 to 0.892, resampling the 7 test speakers).
4. **Retraining recovers a useful but weaker detector.** I re-encoded the real clips in H.264, retrained with the same recipe,
   and got 0.771, 0.928 and 0.947 on seeds 42, 1 and 2 ([intervals below](#how-far-to-trust-the-0998)). Seed 42 uses the same test clips as the 0.998
   run: on their original formats, the retrained model scores 0.791.
5. **The original model does not transfer.** On DFDC, the 0.998 model falls to 0.587. I have not tested
   the retrained models there.

The first two rows are best validation scores and the others are test scores, so compare within each
group. Each DF-TIMIT test set has 140 clips. The full run log is in
[`docs/experiments.md`](docs/experiments.md) (in French).

## How far to trust the 0.998

Do not quote it alone: it depends on the format shortcut above. The 0.882 is a fairer estimate, with
its own limits:

- **Few people, wide intervals.** Each test set has 7 speakers, one of them with real clips only. The 95%
  intervals below resample those speakers. They overlap, so no seed is shown to be better than another.

  | Seed | AUC, aligned formats | 95% interval | AUC, original formats | 95% interval |
  |---|---:|---|---:|---|
  | 42 | 0.771 | 0.627 to 0.923 | 0.791 | 0.657 to 0.932 |
  | 1 | 0.928 | 0.806 to 0.993 | 0.952 | 0.877 to 0.996 |
  | 2 | 0.947 | 0.897 to 0.997 | 0.963 | 0.914 to 1.000 |

- **Some people are much harder.** One speaker, present in two of the test sets, stays near chance in both
  (0.525 and 0.573 on about 20 clips each), while others reach 1.000. The seed changes both the training run
  and the test speakers, so I cannot say how much of the spread each one explains.
- **No interval for the average.** Three seeds are few, and their test sets share some speakers.
- **Formats are closer, not identical.** Only the real clips were re-encoded. Small encoding
  differences may remain.
- **Partial identity separation.** Each fake involves two people, and the split groups by only one.
- **Poor calibration.** At the default threshold, accuracy was 0.700 for the 0.998 model, and 0.700 to
  0.843 for the retrained ones. The probabilities should not be used as they are.
- **Fusion not proven.** The audio is genuine in DF-TIMIT, and I have not run the paper's ablations,
  so these results say nothing about the value of DWF.

This is a research project, not a tool for deciding whether a real video is fake.

## What the repo shows

- **Evaluation guardrails:** speaker-grouped splits by default, and an error if a split is empty or
  has only one class.
- **Traceable results:** each evaluation logs its run, seed, code version, checkpoint and metrics.
- **Speaker-level uncertainty:** each evaluation saves per-clip scores and a 95% interval over test speakers.
- **Tested code:** 337 tests, with lint and CPU tests run by GitHub Actions.
- **Long-run support:** training resumes from the last checkpoint, with SLURM scripts included.
- **Documented interpretation:** the reference code for DWF was not published and one equation in the
  paper gives constant weights as written. My reading is explained in
  [`dwf.py`](src/avt2_dwf/models/dwf.py).

Some experiments are coded but have no real result yet: ablations (face only, audio only, concatenation),
robustness to compression, noise and resizing, an identity-grouped split for FakeAVCeleb, and
`scripts/run_all_experiments.py`, which chains the DF-TIMIT ones. They have only been tested on synthetic data.

I developed this project with the help of an AI coding assistant; choices and results are recorded in
[`docs/experiments.md`](docs/experiments.md).

## Reproduce the original result

These steps reproduce the 0.998 run on the original formats. The format-shortcut test and the
aligned retraining are covered [below](#test-the-format-shortcut).

You need Python 3.10 or later (CI uses 3.11), Linux and a GPU (I used an RTX 3090). Weights and data are not included.

Download [VidTIMIT](https://conradsanderson.id.au/vidtimit/) and
[DeepfakeTIMIT](https://zenodo.org/records/4068245) by hand, unpack them as `VidTimit/` and
`DeepfakeTIMIT/` at the root of the repo, then set up:

```bash
pip install -e ".[preprocessing,dev]"
bash scripts/setup_dftimit.sh
```

Then preprocess, train and evaluate:

```bash
python scripts/preprocess.py
python scripts/train.py +run_name=imagenet_ft model.face_transformer.pretrained=imagenet training.optimizer.lr=2e-5 data.batch_size=4
python scripts/evaluate.py +run_name=imagenet_ft model.face_transformer.pretrained=null
```

## Test the format shortcut

The frames are re-encoded in memory during preprocessing (libx264, preset medium, yuv420p, 25 fps):
source files are only read and the audio is unchanged. Each condition gets its own directory,
`data/processed/dftimit_<condition>`, and needs its own face detection pass over all clips.

| Condition | Re-encoded | CRF |
|---|---|---|
| `tous_crf23` | real and fake clips | 23 |
| `vrais_h264` | real clips only | 23 |
| `tous_crf32` | real and fake clips | 32 |

Same model, no retraining (the 0.748 row and its neighbours), after the steps above:

```bash
python scripts/preprocess_reencoded.py +reencode=tous_crf23
python scripts/preprocess_reencoded.py +reencode=vrais_h264
python scripts/preprocess_reencoded.py +reencode=tous_crf32
python scripts/evaluate_format_shortcut.py +run_name=imagenet_ft
```

The last command reports the test AUC of each condition with a 95% interval that resamples the test
speakers. It stops if the directories do not list the same clips.
A clip that fails in every directory passes that check but changes the test set: with seed 42 it
must report 140 clips and 7 speakers, otherwise do not compare with 0.748.

Retraining on closer formats, here for seed 42 (then 1 and 2, with their own `run_name`):

```bash
python scripts/train.py +run_name=aligned_s42 seed=42 data.processed_root=data/processed/dftimit_vrais_h264 model.face_transformer.pretrained=imagenet training.optimizer.lr=2e-5 data.batch_size=4
python scripts/evaluate.py +run_name=aligned_s42 seed=42 data.processed_root=data/processed/dftimit_vrais_h264 model.face_transformer.pretrained=null
python scripts/evaluate.py +run_name=aligned_s42 seed=42 model.face_transformer.pretrained=null
```

The second command gives the aligned test score, the third the score on the original formats. Both also
report the 95% interval over test speakers.

What can be reproduced, and what cannot:

- **The test without retraining** uses the encoder settings and interval method of the script I ran.
  It needs the data and the 0.998 checkpoint, which are not included. On the per-clip scores of my
  run, the interval code returns the published AUCs and intervals.
- **The retraining commands are not the ones I ran.** The scripts that prepared the data for the 0.771,
  0.928 and 0.947 runs depend on local paths, so they are not in the repo. These commands use the same
  encoder settings and protocol (real clips at CRF 23, fakes unchanged, same training recipe).
- **The re-encoding scripts have no complete run on DF-TIMIT.** One attempt stopped after 244 of 1,070 clips,
  before any score. Training is not deterministic by default, so expect scores to differ.
- **The intervals of the retrained models** come from `scripts/evaluate.py`, run on the saved checkpoints and
  the data prepared for those runs. It gave back the six scores in the table above.

## Next steps

1. Run the re-encoding scripts on all of DF-TIMIT and check that they give 0.748 again.
2. Test the retrained models on DFDC.
3. Run the ablations: DWF against plain concatenation, and the paper's n-frame-wise tokenisation
   against standard patch-wise tokenisation.
4. Train on several datasets, then test on one held out.

## Licences and data

The code is under the [MIT licence](LICENSE). No dataset content is redistributed here.

- **VidTIMIT:** research use permitted, with citation of Sanderson and Lovell, *Multi-Region
  Probabilistic Histograms for Robust and Scalable Identity Inference*, LNCS 5558, 2009.
- **DeepfakeTIMIT:** CC BY-NC-ND 4.0. Cite Korshunov and Marcel,
  [*DeepFakes: a New Threat to Face Recognition? Assessment and Detection*](https://arxiv.org/abs/1812.08685), 2018.
- **DFDC:** subject to [Meta's terms](https://ai.meta.com/datasets/dfdc/).

## Reference

The method is by its authors; this is an independent reimplementation.

Rui Wang, Dengpan Ye, Long Tang, Yunming Zhang and Jiacheng Deng,
[*AVT2-DWF: Improving Deepfake Detection with Audio-Visual Fusion and Dynamic Weighting Strategies*](https://arxiv.org/abs/2403.14974),
arXiv:2403.14974, 2024.
