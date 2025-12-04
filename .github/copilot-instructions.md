# Brain Diffuser - Theta Analysis Project

## Project Overview

This is a neuroscience research project analyzing how **hierarchical latent space manipulations** ("theta") in brain-based image reconstructions affect semantic vs. structural image properties. The workflow uses fMRI-predicted latent codes from a parent project (`/home/rothermm/brain-diffuser`) to reconstruct images with the VDVAE model, applying various theta manipulation strategies.

**Core Hypothesis**: High VDVAE layers encode semantic content (valence/memorability) while low layers encode structural details. Weighted theta vectors test this by emphasizing different layer groups.

## Architecture

### Data Flow
1. **Input**: fMRI-predicted latent vectors (31 hierarchical layers) from parent project at `/home/rothermm/brain-diffuser`
2. **Theta Computation**: Create difference vectors between high/low scoring images using assessors (Emonet for valence, MemNet for memorability)
3. **Theta Variants**: Weight layer groups differently (e.g., `semantic_heavy` emphasizes LOW layers, `structural_heavy` emphasizes HIGH layers)
4. **Reconstruction**: Apply alpha-scaled theta to predicted latents, reconstruct with VDVAE decoder
5. **Evaluation**: Score reconstructions with matching assessors, analyze effects

### Key Components

- **Hierarchical Latent Structure**: 31 layers with hard-coded dimensions (see `layer_dims` arrays in scripts)
  - Layers 0-10 (LOW): Early semantic processing
  - Layers 11-20 (MID): Intermediate features  
  - Layers 21-30 (HIGH): Structural/detail encoding
  - Layer dimensions: `[16, 16, 256×4, 1024×8, 4096×16, 16384]`

- **Theta Variants** (defined in metadata JSONs):
  - `original`: Uniform layer weights (1.0, 1.0, 1.0)
  - `semantic_heavy`: Emphasize LOW (1.0, 0.3, 0.05)
  - `semantic_only`: Only LOW active (1.0, 0.2, 0.0)
  - `balanced`: Moderate all groups (1.0, 0.6, 0.2)
  - `structural_heavy`: Emphasize HIGH (0.05, 0.3, 1.0)
  - `structural_only`: Only HIGH active (0.0, 0.2, 1.0)

- **Assessors**: PyTorch models scoring reconstructions
  - `emonet`: Valence prediction (0-1 scale)
  - `memnet`: Memorability prediction (0-1 scale)
  - Located at `/home/rothermm/brain-diffuser/assessors/`

## Project Conventions

### Path Structure
All scripts use dual base paths:
```python
DATA_DIR = Path('/home/rothermm/brain-diffuser')        # Parent project data
OUTPUT_BASE = Path('/home/rothermm/brain-diffuser-analyze-theta')  # This project
```

**Never hardcode absolute paths in new code** - always derive from `DATA_DIR` or `OUTPUT_BASE`.

### Subject Handling
- Valid subjects: `[1, 2, 5, 7]` (subset from NSD dataset)
- Use `subj{sub:02d}` formatting for directories (e.g., `subj01`, `subj05`)
- All analysis scripts accept `-sub` argument: `python script.py -sub 1`

### Latent Transformation Pattern
Flat latents → hierarchical structure is repeated across scripts:
```python
layer_dims = np.array([2**4, 2**4, 2**8, 2**8, 2**8, 2**8, ...])  # 31 layers
for i in range(31):
    start, end = layer_dims[:i].sum(), layer_dims[:i+1].sum()
    layer_latents[i] = flat_latents[:, start:end].reshape(N, C, H, W)
```
Reference shapes come from `ref_stats` obtained via `ema_vae.decoder(..., get_latents=True)`.

### File Naming Conventions
- Theta files: `subj{XX}_{assessor}_theta_{variant}.npy`
- Metadata: `subj{XX}_{assessor}_metadata.json`
- Reconstruction dirs: `subj{XX}/emonet_{variant}_alpha_{value}/`
- Scores: `{assessor}_scores.pkl` (pickled dict structure: `{variant: {alpha: [scores]}}`)

## Workflow & Dependencies

### Execution Order (numbered scripts/slurm jobs)
1. **Theta computation** (manual/notebook): Generate weighted theta variants → `results/hybrid_theta/`
2. **03_vdvae_reconstruct_hierarchical_theta.sh**: Test hierarchical theta with small image set
3. **04_semantic_heavy_reconstruct_all.sh**: Full reconstruction (~982 images × 6 variants × 7 alphas)
4. **05_assessor_scores_hybrid_thetas.sh**: Score all reconstructions (submit per subject)
5. **06_analyze_hybrid_theta_effects.sh**: Statistical analysis and visualization

### SLURM Environment
All scripts expect:
- Conda environment: `brain-diffuser`
- Standard modules: `module load miniconda`
- GPU jobs: Use `--gres=gpu:1` (reconstruction scripts)
- CPU jobs: Analysis/scoring can run on `--partition=normal`

Activation pattern in all SLURM scripts:
```bash
source $CONDA_ROOT/bin/activate
eval "$(conda shell.bash hook)"
conda activate brain-diffuser
```

### External Dependencies (from parent project)
- VDVAE model: `/home/rothermm/brain-diffuser/vdvae/` (requires `sys.path.append`)
- Test stimuli: `data/processed_data/subj{XX}/nsd_test_stim_sub{X}.npy`
- Predicted latents: `data/predicted_features/subj{XX}/nsd_vdvae_nsdgeneral_pred_sub{X}_31l_alpha50k.npy`
- Assessor models: Imported from `assessors/` directory

## Common Patterns

### Loading Assessors
```python
sys.path.append(str(DATA_DIR / 'assessors'))
from emonet_torch import emonet_predictor
from memnet_torch import memnet_predictor
```

### Loading VDVAE
```python
sys.path.append('/home/rothermm/brain-diffuser/vdvae')
from model_utils import set_up_data, load_vaes
H = dotdict({...})  # Config dict with restore paths
H, preprocess_fn = set_up_data(H)
ema_vae = load_vaes(H)
```

### Alpha Value Convention
- Range: `[-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5]`
- Alpha=0 is baseline (unmodified predicted latents)
- Negative alphas move opposite theta direction
- Applied as: `modified_latent = predicted_latent + alpha * theta`

## Testing & Debugging

- **Small-scale testing**: Use `--n_images` argument to limit reconstruction (e.g., `--n_images 10`)
- **Check outputs**: Reconstructions saved as PNG grids, inspect visually before full runs
- **Score validation**: Verify score distributions are reasonable (Emonet: ~0.2-0.8, MemNet: ~0.5-0.9)
- **Layer structure errors**: Most bugs involve shape mismatches - always validate against `ref_stats` shapes

## Analysis Outputs

- **Statistics**: CSVs in `results/statistics/hybrid_theta_analysis/` (means, stds, effect sizes, p-values)
- **Figures**: Publication plots in `figures/hybrid_theta_analysis/` (trajectories, heatmaps, comparisons)
- **Raw scores**: Pickled data in `results/assessor_scores/hybrid_theta/subj{XX}/`

All analysis uses **subject averaging** - compute statistics across subjects 1, 2, 5, 7.
