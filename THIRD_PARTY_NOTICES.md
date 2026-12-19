# Third-Party Notices

This repository includes original source code released under the Apache License 2.0 (see [LICENSE](LICENSE)). The optional hour-scale long-audio speaker stitching pipeline (`dots_scribe.speaker_embeddings` and `dots_scribe.vbx`) incorporates algorithms and references pretrained weights from the following third-party open-source projects:

## 1. BUTSpeechFIT / VBx
- **Upstream:** https://github.com/BUTSpeechFIT/VBx
- **License:** Apache License 2.0
- **Usage:** The Variational Bayes x-vector clustering formulation (`vbx_cluster`, `PLDATransform`) in `src/dots_scribe/vbx.py` follows the algorithm published in:
  > Federico Landini, Ján Profant, Mireia Diez, and Lukáš Burget, *"Bayesian HMM clustering of x-vector sequences (VBx) in speaker diarization: theory, implementation and analysis on standard tasks"*, Computer Speech & Language, 2022.

## 2. WeSpeaker (ResNet34-LM)
- **Upstream:** https://github.com/wenet-e2e/wespeaker
- **License:** Apache License 2.0 (architecture code)
- **Pretrained weights:** [`pyannote/wespeaker-voxceleb-resnet34-LM`](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) (CC-BY-4.0, downloaded separately at runtime by the user; not bundled in this repository)
- **Usage:** Pure-PyTorch ResNet34 + TSTP architecture in `src/dots_scribe/speaker_embeddings.py`.

## 3. pyannote-audio & `pyannote/speaker-diarization-community-1`
- **Upstream:** https://github.com/pyannote/pyannote-audio
- **License:** MIT License (code); [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) pretrained PLDA parameters (`plda/xvec_transform.npz`, `plda/plda.npz`) are distributed under CC-BY-4.0 (downloaded separately at runtime by the user; not bundled in this repository)
- **Usage:** Two-stage AHC (centroid linkage + Euclidean distance) + PLDA-VBx clustering workflow and PLDA setup transform in `src/dots_scribe/vbx.py`.
