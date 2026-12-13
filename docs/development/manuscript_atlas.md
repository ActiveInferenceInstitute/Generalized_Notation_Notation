# Rebuilding the GNN graphical abstracts

The [manuscript](../manuscript/README.md) starts with a probability flow diagram and four graphical abstracts. The [source supplement](../manuscript/S01_source_surface.md) gives their derivation. The [static perception model](../../input/gnn_files/basics/static_perception.md) supplies the likelihood, transition tensor and prior through the public parser.

| PDF page | Figure | Quantity | Independent check |
|---|---|---|---|
| 1 | [Cover](../../output/figures/gnn_atlas_cover.png) | Joint probability | Margins recover prior and evidence |
| 2 | [Matrices](../../output/figures/gnn_atlas_matrices.png) | Sensor columns and action slices | Vary every transition axis independently |
| 3 | [Conditioning](../../output/figures/gnn_atlas_conditioning.png) | Posterior over states | Compare with exact rational weights |
| 4 | [Landscape](../../output/figures/gnn_atlas_landscape.png) | Variational free energy at fixed prior | Recover surprise plus posterior divergence |
| 5 | [Information](../../output/figures/gnn_atlas_information.png) | Information gain across priors | Average the posterior divergences to the prior |

## Source and layout

The [finite channel](../../src/gnn/manuscript/atlas.py) enumerates probabilities with natural logarithms. The [plotting code](../../scripts/lib/manuscript_atlas.py) draws each chart at print resolution. The [figure builder](../../scripts/manuscript_build_figures.py) binds the source model, calculation, drawing library and individual entry point to each PNG digest. A change to the example requires reviewing the prose and label positions. The drawing code stops if its assumptions no longer hold.

The template reads the cover from [config.yaml](../manuscript/config.yaml). The [project preamble](../manuscript/preamble.md) places four fixed sheets before the contents in the combined PDF. Each sheet carries a selectable equation and a short explanation. In the web edition the supplement pairs the same figures with their derivations. The separate pipeline overview remains in the text abstract.

## Verification

Use the frozen development environment from the repository root.

```bash
uv run --frozen --no-sync python -m pytest tests/main/test_manuscript_atlas.py
uv run --frozen --no-sync python -m scripts.manuscript_build_figures
```

Run the complete [template rendering and custody procedure](../RUN_GUIDE.md#manuscript-rendering-and-custody) from a committed source revision. A figure rebuild changes generated files and requires publication renewal. Then use Poppler's `pdftotext` and `pdfimages` through the [page checker](../../scripts/check_manuscript_atlas.py).

```bash
uv run --frozen --no-sync python scripts/check_manuscript_atlas.py
```

The checker validates page order, source digests, opacity and every embedded RGB pixel. Inspect each rendered page as well. Pixel equality alone cannot detect an image obscured by other content. These checks exercise finite inference and publication. They provide no policy execution, experimental data or cross-backend equivalence claim.
