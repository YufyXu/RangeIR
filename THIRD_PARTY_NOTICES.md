# Third-party notices

- This implementation builds on DFPIR, "Degradation-Aware Feature Perturbation
  for All-in-One Image Restoration" (CVPR 2025):
  https://github.com/TxpHome/DFPIR.
- The base network includes code attributed to PromptIR, "Prompting for
  All-in-One Blind Image Restoration", by Vaishnav Potlapalli, Syed Waqas Zamir,
  Salman Khan and Fahad Shahbaz Khan: https://arxiv.org/abs/2306.13090.
  The Academic Public License for inherited PromptIR code and modifications
  is reproduced in [licenses/PromptIR-LICENSE.md](licenses/PromptIR-LICENSE.md).
- The image utility source attributes its code to Boyun Li.
- Window statistics reference TLC (Chu et al., ECCV 2022); the matching and
  load-balancing objectives reference QuReC, equations 7 and 5, respectively.
- CLIP is an external dependency from https://github.com/openai/CLIP
  and is distributed under its own license.

No DFPIR license text is included in the supplied source. Distribution rights
for inherited DFPIR code require confirmation from its rights holders.
The PromptIR license does not establish a license for the entire repository.
