# Rebuilding the GNN graphical abstracts

The [manuscript](../manuscript/README.md) follows two [state-space examples](../gnn/state_space_models.md) through the public parser. The [source supplement](../manuscript/S01_source_surface.md) derives the quantities. Use a black cover and white pages with grayscale and red marks. Labels and line styles retain meaning without colour.

| Page | Source image | Scientific question | Independent check |
|---|---|---|---|
| 1 | [Cover](../../output/figures/gnn_atlas_cover.png) | What might a sensor report? | Compute the binary predictive masses and first Gaussian marginal. |
| 2 | [Observation operators](../../output/figures/gnn_atlas_matrices.png) | What is a column? | Apply each matrix to its last coordinate vector. |
| 3 | [Binary update](../../output/figures/gnn_atlas_conditioning.png) | What changes after a reading? | Compare with rational weights and recover the prior. |
| 4 | [Gaussian update](../../output/figures/gnn_atlas_landscape.png) | Can position trade off with bias? | Solve independently in precision coordinates. |
| 5 | [Observability](../../output/figures/gnn_atlas_information.png) | Can time distinguish two explanations? | Evaluate a matrix power and substitute an identity transition. |

## Source and layout

The [numerical module](../../src/gnn/manuscript/atlas.py) reads the finite and linear-Gaussian models. Its oscillator example uses the prior directly for the first reading. The [plotting code](../../scripts/lib/manuscript_atlas.py) draws each chart at print resolution. The [figure builder](../../scripts/manuscript_build_figures.py) binds the source model, calculation, drawing library and individual entry point to each PNG digest. A change to the example requires reviewing the prose and label positions. The drawing code stops if its assumptions no longer hold.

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

## Compare the companion papers

The manuscripts use different fixtures. Reading them as one experiment would obscure which assumptions and state order each calculation uses. Each source link below points to the revision used for this comparison.

| Paper | What to check | Boundary |
| --- | --- | --- |
| [Core](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/f3b2ef58f2185e631b4670fc924b1f2ef5e67b8b/docs/manuscript) | Reproduce the 9/11 posterior after reading zero, then minimize the variational free energy. | Static binary sensor, uniform prior. |
| [gnn-models](https://github.com/ActiveInferenceInstitute/gnn-models/tree/07787fd681e856cdb6abaf07339103f81b7ae53c/docs/manuscript) | Vary the initial state-zero mass around 1/15. | The controlled instrument has three readings. Its matrix differs from the core example. |
| [gnn-execute](https://github.com/ActiveInferenceInstitute/gnn-execute/tree/3b26a3f93fe602fbca75062df69f22ed5569d2cc/docs/manuscript) | Check 11/39 and 11/144 against the two action histories. | Both condition on the fixed sequence of readings 0 and 2. |
| [gnn-viz](https://github.com/ActiveInferenceInstitute/gnn-viz/tree/e751f89d80c50beb675455053b910375d66f1868/docs/manuscript) | Track which state the chart highlights before interpreting the order of the actions. | Taking the complement reverses a signed difference. |
| [gnn-router](https://github.com/ActiveInferenceInstitute/gnn-router/tree/41ac8f1b6983fbe1f797afee4d5c1bf0d4cac2d0/docs/manuscript) | Compare the weighted mixture 3/4 with the independent result 6/7. | The interval from 2/3 to 1 allows other couplings with the same sensor marginals. |
| [gnn-orchestrate](https://github.com/ActiveInferenceInstitute/gnn-orchestrate/tree/a47a2122231acc94d408333b28c2e6503c7bace2/docs/manuscript) | Compare feedback with the counterfactual obtained by counting the same history twice. | This example uses a different beacon and a lamp. Its fused probability is 8/9. |
| [gnn-connector](https://github.com/ActiveInferenceInstitute/gnn-connector/tree/b774296419ebbe9f84c7372946df1a4c45641be0/docs/manuscript) | Inspect what survives a round trip through a target representation. | A readable export can still lose model information. |
| [gnn-categorical](https://github.com/ActiveInferenceInstitute/gnn-categorical/tree/f8aa7f372328054a85ead23ae86a330e4251f191/docs/manuscript) | Follow the distinction between schema laws, stochastic data and posterior inference. | The conclusions apply to the stated fragment. |
| [ActiveInferenceCategoryTheory](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/tree/01b8f3bfda1ff6b91e70584e032f7a4bf79b0b6e/docs/manuscript) | Compose a stochastic channel with its prior-dependent Bayesian inverse. | Preserving the chosen prior permits a contraction on other distributions. |

## Run the finite channels lab

Open [channel_lab.html](channel_lab.html) locally alongside [channel_math.js](channel_math.js) and [channel_lab.js](channel_lab.js). The plots work offline. The links to full papers use GitHub. Choose an experiment, vary the parameters, then save the displayed curve as CSV. The controls in each row identify the selected point, including the current slider values. The grid samples the function and can omit the exact selected point.

1. **Observation.** Use the posterior button to make the KL gap zero. Change the reading and check why the expected information stays fixed at the same prior.
2. **Control.** Set the prior to 1/15. Switch the second reading while keeping the prior fixed. The curves meet for every reading.
3. **Dependence.** Move both joint masses within their attainable intervals. The independent posterior is one point in that set.
4. **Feedback.** Compare a returned belief with a hypothetical copy treated as independent. The receiver here already has both readings.
5. **Inversion.** Watch the distance between the two initial conditions decrease. The reference prior defines a reverse channel that stays fixed during the iteration.

The lab computes illustrative finite distributions using JavaScript numbers. It does not launch scientific backends. From the checkout root, run the independent [numerical tests](../../tests/scripts/test_channel_lab.cjs) with Node.js.

```sh
node --test tests/scripts/test_channel_lab.cjs
```

The checks include explicit enumeration of the two latent states on a 301-point prior grid for every second reading, both point beliefs in the variational objective, inadmissible conditional tables and the exact geometric factor in the return channel.
