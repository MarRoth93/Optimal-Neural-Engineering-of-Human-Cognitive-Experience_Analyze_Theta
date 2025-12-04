# Brain Diffuser - Hierarchical Theta Analysis

This repository extends the work from [Optimal Neural Engineering of Human Cognitive Experience](https://github.com/MarRoth93/Optimal-Neural-Engineering-of-Human-Cognitive-Experience), providing tools and analysis for investigating how hierarchical latent space manipulations affect semantic versus structural properties in brain-based image reconstructions.

## Overview

While the parent project demonstrated the ability to reconstruct images from fMRI activity and manipulate their semantic properties (valence and memorability), this extension focuses on **understanding the hierarchical organization of these manipulations** within the VDVAE latent space.

### Research Question

**How do different layers of the VDVAE's hierarchical latent space contribute to semantic versus structural image properties?**

Our hypothesis: 
- **Low layers (0-10)**: Encode high-level semantic content (valence, memorability)
- **Mid layers (11-20)**: Encode intermediate features
- **High layers (21-30)**: Encode structural details and fine-grained features

## Key Contributions

1. **Weighted Theta Variants**: Development of layer-specific weighting schemes to isolate semantic vs. structural effects
2. **Hierarchical Analysis**: Systematic evaluation of how 31 VDVAE layers contribute to perceptual changes
3. **Cross-Subject Validation**: Analysis across 4 subjects from the NSD dataset to identify consistent patterns
4. **Effect Quantification**: Statistical measurement of semantic/structural trade-offs using assessor scores

## Architecture

### Data Flow

```
fMRI Activity (Parent Repo)
    ↓
Predicted Latents (31 layers)
    ↓
Theta Computation (High vs. Low scorers)
    ↓
Weighted Layer Manipulation
    ↓
VDVAE Reconstruction
    ↓
Assessor Scoring & Analysis
```

### Theta Variants

We test 6 weighted variants to probe the layer hierarchy:

| Variant | LOW (0-10) | MID (11-20) | HIGH (21-30) | Purpose |
|---------|------------|-------------|--------------|---------|
| `original` | 1.0 | 1.0 | 1.0 | Baseline (uniform weighting) |
| `semantic_heavy` | 1.0 | 0.3 | 0.05 | Emphasize semantic changes |
| `semantic_only` | 1.0 | 0.2 | 0.0 | Pure semantic manipulation |
| `balanced` | 1.0 | 0.6 | 0.2 | Moderate all layers |
| `structural_heavy` | 0.05 | 0.3 | 1.0 | Emphasize structural changes |
| `structural_only` | 0.0 | 0.2 | 1.0 | Pure structural manipulation |

### Alpha Scaling

Each variant is tested across 7 alpha values: `[-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5]`
- **Alpha = 0**: Baseline (original fMRI prediction)
- **Positive alpha**: Move toward high-scoring direction
- **Negative alpha**: Move toward low-scoring direction

## Repository Structure

```
brain-diffuser-analyze-theta/
├── scripts/                          # Python analysis scripts
│   ├── reconstruct_semantic_heavy_all.py      # Full reconstruction pipeline
│   ├── assessor_scores_hybrid_thetas.py       # Score computed reconstructions
│   ├── analyze_hybrid_theta_effects.py        # Statistical analysis
│   └── visualize_layer_specific_theta.py      # Layer-wise visualization
├── slurm_scripts/                    # SLURM job submission scripts
│   ├── 03_vdvae_reconstruct_hierarchical_theta.sh
│   ├── 04_semantic_heavy_reconstruct_all.sh
│   ├── 05_assessor_scores_hybrid_thetas.sh
│   └── 06_analyze_hybrid_theta_effects.sh
├── results/
│   ├── hybrid_theta/                 # Computed theta vectors & metadata
│   ├── hybrid_theta_reconstructions/ # Generated images (~982 × 6 × 7)
│   ├── assessor_scores/              # Pickled score data
│   └── statistics/                   # Statistical summaries
├── figures/
│   └── hybrid_theta_analysis/        # Publication-ready plots
└── logs/                             # SLURM job logs
```

## Workflow

### Prerequisites

1. **Parent Repository**: Clone and set up [Optimal Neural Engineering](https://github.com/MarRoth93/Optimal-Neural-Engineering-of-Human-Cognitive-Experience)
2. **Environment**: Conda environment `brain-diffuser` with dependencies from parent repo
3. **Data Access**: NSD dataset subjects 1, 2, 5, 7 (fMRI predictions must be generated via parent repo)

### Pipeline Execution

```bash
# 1. Generate weighted theta vectors (Jupyter notebook or Python script)
#    Output: results/hybrid_theta/subj{XX}_{assessor}_theta_{variant}.npy

# 2. Test reconstruction with small sample
sbatch slurm_scripts/03_vdvae_reconstruct_hierarchical_theta.sh

# 3. Run full reconstruction (~982 images × 6 variants × 7 alphas per subject)
for sub in 1 2 5 7; do
    sbatch slurm_scripts/04_semantic_heavy_reconstruct_all.sh $sub
done

# 4. Compute assessor scores for all reconstructions
for sub in 1 2 5 7; do
    sbatch slurm_scripts/05_assessor_scores_hybrid_thetas.sh $sub
done

# 5. Perform statistical analysis and generate figures
sbatch slurm_scripts/06_analyze_hybrid_theta_effects.sh
```

### Quick Test Run

For development/debugging, use the `--n_images` flag to limit reconstruction:

```bash
python scripts/reconstruct_semantic_heavy_all.py -sub 1 --n_images 10
```

## Key Findings

### Layer-Specific Effects

Analysis of theta magnitude across layers reveals:
- **Layer 30** (highest): Most discriminative for both valence and memorability
- **Low layers (0-10)**: Moderate magnitude, consistent semantic effects
- **Mid-High layers (20-30)**: Highest magnitude, structural detail encoding

### Variant Performance

From `results/hybrid_theta/summary_all_subjects_assessors.csv`:
- **Semantic-heavy variants** achieve ~41% of original theta magnitude
- **Structural-heavy variants** achieve ~80% of original theta magnitude
- **Balanced variant** provides ~54% magnitude as middle ground

### Cross-Subject Consistency

- **Hierarchical theta mean correlation**: 0.15-0.19 across subjects
- **Flat theta mean correlation**: 0.29-0.42 across subjects
- Indicates shared semantic structures with individual encoding variations

## Assessors

Two neural network models evaluate reconstruction quality:

1. **Emonet** (Valence Prediction)
   - Range: 0-1 (negative to positive valence)
   - Trained on emotional face/scene datasets
   - Located: `/home/rothermm/brain-diffuser/assessors/emonet_torch.py`

2. **MemNet** (Memorability Prediction)
   - Range: 0-1 (low to high memorability)
   - Trained on LaMem dataset
   - Located: `/home/rothermm/brain-diffuser/assessors/memnet_torch.py`

## Development Notes

### Path Convention

All scripts use a dual-path structure:
```python
DATA_DIR = Path('/home/rothermm/brain-diffuser')  # Parent project
OUTPUT_BASE = Path('/home/rothermm/brain-diffuser-analyze-theta')  # This project
```

**Never hardcode absolute paths** - always derive from these base paths.

### Subject Formatting

- Valid subjects: `[1, 2, 5, 7]`
- Directory format: `subj01`, `subj02`, `subj05`, `subj07`
- Use: `f"subj{sub:02d}"` for consistent formatting

### SLURM Environment

Standard activation in all job scripts:
```bash
module load miniconda
source $CONDA_ROOT/bin/activate
eval "$(conda shell.bash hook)"
conda activate brain-diffuser
```

## Citation

If you use this work, please cite both this extension and the original parent repository:

```bibtex
@article{roth2024optimal,
  title={Optimal Neural Engineering of Human Cognitive Experience},
  author={Roth, Marco and ...},
  journal={...},
  year={2024},
  note={GitHub: https://github.com/MarRoth93/Optimal-Neural-Engineering-of-Human-Cognitive-Experience}
}
```

## License

[Specify license - typically should match parent repository]

## Contact

For questions or collaboration:
- Main repository: [Optimal Neural Engineering](https://github.com/MarRoth93/Optimal-Neural-Engineering-of-Human-Cognitive-Experience)
- Issues: Please open an issue on this repository

## Acknowledgments

This work builds upon:
- The Natural Scenes Dataset (NSD) from the Allen Institute
- The VDVAE architecture for hierarchical image generation
- Assessor models for valence (Emonet) and memorability (MemNet) prediction
