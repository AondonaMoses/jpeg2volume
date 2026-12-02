# jpeg2volume: Metadata-Free 3D MRI Reconstruction from Unstructured JPEG Archives

A unified transformer-and-GAN framework that reconstructs coherent 3D MRI volumes from **unordered, incomplete JPEG slice archives**, jointly handling slice reordering, missing-slice completion, volumetric reconstruction, and adversarial refinement, without any spatial metadata, k-space, or intact DICOM structure.

This repository accompanies the paper *"From Disorder to Volume: Transformer-Based 3D MRI Reconstruction from Unstructured JPEG Archives"* (MICCAI 2026 AFRICAI Workshop). [Paper (open access)](https://papers.miccai.org/miccai-2026-sat/paper/AFRICAI_018.pdf)

## Motivation

In many resource-limited imaging centers, particularly across Sub-Saharan Africa, MRI studies are archived as collections of JPEG images without spatial metadata. This format is storage-efficient but discards slice order and positioning, rendering the data unusable by modern 3D pipelines (which assume DICOM or NIfTI). Existing reconstruction methods assume access to k-space, known acquisition geometry, or intact modality structure, assumptions that break in these settings. This work unlocks such archives for retrospective analysis with modern AI.

The setting poses three coupled challenges: lossy JPEG compression, unknown slice ordering, and partially missing slices.

## Method

A three-stage end-to-end pipeline:

1. **Stage 1: Slice Reordering and Completion.** An attention-pooling tokenizer compresses each 2D JPEG slice into a compact token for order-invariant processing. A reordering transformer (no positional encodings) infers spatial arrangement from anatomical content (1A), and a masked-autoencoder-style decoder reconstructs missing slices conditioned on the inferred sequence (1B). A joint model performs both (1C).
2. **Stage 2: 3D Volume Reconstruction.** The reordered, completed slices are stacked and reconstructed by a ViViT-based encoder-decoder with spatio-temporal self-attention, trained with MSE, L1, and SSIM losses.
3. **Stage 3: Volume Refinement.** An ESRGAN-inspired module with 3D Residual-in-Residual Dense Blocks and a 3D PatchGAN discriminator restores fine anatomical detail via perceptual and adversarial losses.

## Results (BraTS 2021, T2)

Under realistic corruption (random slice permutation and 20% slice removal):

| Resolution | PSNR (dB) | SSIM |
|---|---|---|
| 32 × 128 × 128 | 26.84 | 0.8847 |
| 64 × 128 × 128 | 26.58 | 0.8776 |
| **32 × 192 × 192** | **27.29** | **0.8993** |
| 64 × 192 × 192 | 26.60 | 0.8758 |

Best end-to-end quality is achieved at 32 × 192 × 192 (27.29 dB PSNR, 0.8993 SSIM). Metadata degradation costs only 0.78 dB PSNR relative to ideal ordered and complete inputs. Against a multimodal UNet baseline (which receives T1, T1ce, and FLAIR), the method attains +1.02 dB PSNR at 32 × 128 × 128 using only corrupted, single-modality T2. Higher in-plane resolution consistently improves quality, while doubling slice depth degrades it, a trade-off originating in volumetric reconstruction complexity rather than reordering errors.

Full tables are in the paper.

## Repository structure

```
jpeg2volume/
├── data_prep/
│   ├── extract_modality.py      select one modality per BraTS case
│   └── nifti_to_jpeg.py         NIfTI volumes to per-case JPEG slice folders
├── shared/                      slice encoder, transformer blocks, Stage 1 dataset
├── preprocessing/
│   ├── reordering/              Stage 1A
│   ├── missing_slices/          Stage 1B
│   └── combined/                Stage 1C
├── reconstruction/              Stage 2 (ViViT)
├── refinement/                  Stage 3 (3D RRDB + PatchGAN)
├── end_to_end_pipeline.py       Stage 1 followed by Stage 2 evaluation
├── visualization/               figure and NIfTI export across stages
├── slurm/
│   ├── config.sh                paths and environment (edit this)
│   ├── common.sh                shared job setup
│   ├── experiments/             one file per resolution
│   ├── stages/                  one job script per stage
│   └── submit_experiment.sh     submits all stages with dependencies
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/AondonaMoses/jpeg2volume.git
cd jpeg2volume
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12 and PyTorch 2.9 on a single NVIDIA A100 GPU. End-to-end inference takes about 210 ms per volume at 32 × 128 × 128, with peak memory around 5.4 GB for Stage 2 at 64 × 192 × 192. Training and inference scripts detect multiple GPUs and relaunch themselves with `torchrun` (DDP) automatically.

## Data

Experiments use the [BraTS 2021](https://www.synapse.org/brats2021) dataset, which must be obtained from the organisers under their data use terms. No imaging data is distributed with this repository.

```bash
python data_prep/extract_modality.py \
    --brats_root /path/to/BraTS2021 \
    --output_dir /path/to/data/t2 \
    --modality_keys t2

python data_prep/nifti_to_jpeg.py \
    --nifti_root /path/to/data/t2 \
    --jpeg_root /path/to/data/JPEG \
    --json_log /path/to/data/JPEG/nifti_to_jpeg_log.json \
    --quality 90 --self_check
```

For the T2-FLAIR sequence in BraTS 2021, use `--modality_keys flair`. Cases are split 70/15/15 into train, validation and test in sorted case order (875 / 188 / 188 for the 1,251 BraTS 2021 volumes). Background-only slices are removed during conversion. Stage 1 training applies synthetic degradation on the fly: (A) random slice permutation, (B) random removal of 20% of slices, and (C) both combined.

## Training and evaluation

Each stage has its own `train.py` and `inference.py`; run any of them with `--help` for the full argument list. The exact settings used for each stage are in `slurm/stages/`. A minimal sequence at 32x128x128:

```bash
DATA=/path/to/data
COMMON="--jpeg_root $DATA/JPEG --nifti_root $DATA/t2 --json_log $DATA/JPEG/nifti_to_jpeg_log.json"

python preprocessing/reordering/train.py $COMMON --output_dir checkpoints/reordering \
    --image_size 32 128 128 --patch_size 32 32 --use_ranking_loss

python preprocessing/missing_slices/train.py $COMMON --output_dir checkpoints/missing \
    --image_size 32 128 128 --patch_size 32 32 --missing_ratio 0.2

python preprocessing/combined/train.py $COMMON --output_dir checkpoints/combined \
    --image_size 32 128 128 --patch_size 32 32 --lr 5e-5 \
    --pretrained_a checkpoints/reordering/best_model.pth \
    --pretrained_b checkpoints/missing/best_model.pth

python reconstruction/train.py $COMMON --output_dir checkpoints/reconstruction \
    --image_size 32 128 128 --patch_size 8 16 16 --depth 6 --heads 8 --dim_head 32

python end_to_end_pipeline.py $COMMON \
    --task2_checkpoint checkpoints/combined/best_model.pth \
    --task1_checkpoint checkpoints/reconstruction/best_model.pth \
    --t1_image_size 32 128 128 --output_dir results/end_to_end
```

All training scripts accept `--resume <checkpoint>`.

## Running on a SLURM cluster

1. Set `DATA`, `VENV` and the module loads in `slurm/config.sh`.
2. Prepare the data once:
   ```bash
   mkdir -p logs
   sbatch --account=<your-account> slurm/stages/00_dataprep.sh
   ```
3. Submit a full experiment from the repository root:
   ```bash
   bash slurm/submit_experiment.sh 32x128x128 --account=<your-account>
   ```

Available experiments are `32x128x128`, `64x128x128`, `32x192x192` and `64x192x192`. Each writes only to `$DATA/experiments/exp_<name>/`, so they can run concurrently. The Stage 1 chain (01 to 03) and the Stage 2/3 chain (04 to 07) run in parallel; end-to-end evaluation (08) waits for both.

Training stages resume automatically from the newest checkpoint in their output folder. If a job reaches its time limit, resubmit that stage and then the stages after it:

```bash
sbatch --account=<your-account> --export=ALL,EXP_NAME=32x128x128 slurm/stages/04_recon.sh
```

Figures are produced with `slurm/stages/10_export_figures.sh` and `11_paper_grid.sh` (the latter needs `CASES` set in `--export`).

## Future work

Planned extensions cover real-world validation and the training objectives:

- **Validation on real clinical JPEG archives.** All current experiments use JPEG archives simulated from BraTS 2021 NIfTI volumes. The next step is to evaluate on genuine JPEG MRI archives from imaging centres in Sub-Saharan Africa, which carry real-world variation in compression settings, scanners, field strengths, windowing and slice selection that simulation does not capture.
- **Pix2Pix-style conditional adversarial loss.** The Stage 3 discriminator currently judges the refined volume on its own. A Pix2Pix formulation would condition it on the input (the Stage 2 reconstruction or the corrected slice stack), so it learns whether the output is a plausible refinement of that specific input rather than any realistic volume, combined with the existing L1 term.
- **Adversarial supervision in Stage 2.** Adding a conditional GAN term to the reconstruction loss could recover fine texture earlier in the pipeline and reduce reliance on a separate refinement stage.
- **Frequency and structure-aware losses.** Fourier-domain or gradient-based losses to better preserve edges and high-frequency anatomical detail lost to JPEG compression.
- **Volumetric perceptual loss.** Replacing the per-slice 2D VGG-16 perceptual loss with features from a 3D or medical-imaging pretrained network, so perceptual similarity is measured across slices as well as within them.
- **End-to-end fine-tuning.** Training all three stages jointly so the reconstruction and refinement losses can correct residual Stage 1 ordering and completion errors.

## Citation

If you use this code, please cite:

```bibtex
@InProceedings{IorAon_From_MICCAISAT2026,
  author    = {Iorumbur, Aondona Moses and Pennisi, Matteo and Raymond, Confidence and Zhang, Dong and Ibitoye, Ayo Zacchaeus and Anazodo, Udunna C. and Spampinato, Concetto},
  title     = {From Disorder to Volume: Transformer-Based 3D MRI Reconstruction from Unstructured JPEG Archives},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Workshops and Challenges},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  volume    = {LNCS 17264}
}
```

## Acknowledgements

This work was supported by AFRICAI, the African Network for Artificial Intelligence in Biomedical Imaging, through the AFRICAI Mentorship Awards, which provided funding and computing resources via the Pattern Recognition and Computer Vision (PeRCeiVe) Lab, University of Catania. Additional computing resources were provided by the Digital Research Alliance of Canada through the Multimodal Imaging of Neurodegenerative Diseases (MiND) Lab, Montreal Neurological Institute, McGill University. The work was partially supported by the European Union, NextGenerationEU, Mission 4 Component 2 Line 1.3, through the PNRR MUR project PE0000013, FAIR "Future Artificial Intelligence Research" (CUP E63C22001940006).

## License

Released under the MIT License. See [`LICENSE`](LICENSE).