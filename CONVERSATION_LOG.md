# Conversation Log — 2×2 Richardson-Lucy Toy Model

This is a record of the conversation that produced `richardson_lucy_toy.py`,
`make_slides.py`, and `slides.pdf` in this directory. Per request: the
user's messages and my clarifying questions are reproduced verbatim; my own
reasoning and intermediate steps (tool calls, debugging, file edits) are
summarized rather than shown command-by-command.

---

## 1. Kickoff — planning the toy model

**User:**
> I want to write a 2x2 toy richardson lucy algorithms to exemplify the artifacts and statsitical errors. Let's plan it. Ask me questions

**My questions (verbatim):**

> **1. What does "2x2" refer to?**
> - A literal 2×2-pixel image (the smallest possible case, so you can work through the math by hand / show a full transition matrix), or
> - A small-but-visual image (e.g. 32×32 or 64×64) convolved with a compact PSF, with "toy" meaning simplified/pedagogical rather than tiny?
>
> **2. Forward model — what corrupts the image?**
> - PSF: something simple like a 2×2 or 3×3 box/Gaussian blur kernel, or literally a 2×2 mixing matrix (no spatial convolution at all, just linear mixing between 2 pixels)?
> - Noise: pure Poisson (the statistically "correct" assumption for RL), Poisson + read noise (Gaussian), or also a clean no-noise baseline for comparison?
> - Boundary handling (if there's real convolution): periodic, zero-padding, or reflect? This matters a lot for edge artifacts.
>
> **3. Which artifacts/errors do you want the toy to *demonstrate*, specifically?** (pick the ones you care about — I can build the plan around them)
> - Noise amplification / overfitting as iteration count grows (classic RL semi-convergence)
> - Ringing / Gibbs-like oscillation near sharp edges
> - Non-negativity bias (RL is multiplicative, stays ≥0, which biases estimates in low-count regions)
> - Sensitivity to PSF mis-specification (using a slightly wrong PSF for deconvolution)
> - Bias–variance tradeoff vs. iteration number, with a stopping-criterion discussion
>
> **4. Output format?**
> - A Python script/notebook with matplotlib figures?
> - An interactive artifact (HTML) where someone can adjust iteration count, noise level, PSF, and watch the image + error curves update live?
> - Or both — code for the "real" computation plus a write-up?
>
> **5. Statistical framing you want made explicit?**
> Do you want the plan to derive RL as EM/MLE under a Poisson model (so the "why" of the multiplicative update is grounded), or just implement the update rule and empirically show its behavior?
>
> **6. Ground truth & metrics?**
> Since it's a toy, you presumably know the true underlying image. Do you want quantitative error tracking (MSE, bias, variance across repeated noise draws) plotted vs. iteration, or is this purely qualitative/visual (side-by-side images)?

**User:**
> 2x2 mixing matrix. 2 pixel in the image and 2 bin in the data (so no need to handle boundary). Pure Poisson noise. Artifacts due to RL being a single point estimate (just statistical noise)

*I laid out the forward model (E[d] = Hx, d ~ Poisson) and the RL update, proposed treating the likelihood surface as directly plottable and the inverse as closed-form since the system is exactly 2×2, and proposed concrete defaults: a mildly cross-talking H, a moderate-count and a low-count true image, iteration/replicate counts, and — as the centerpiece — comparing RL's trajectory against the exact 2D likelihood contour. I ended with two remaining decisions:*

**My questions (verbatim):**

> 1. **Script vs. notebook** — plain `.py` producing saved figures, or a Jupyter notebook you'll run interactively?
> 2. Happy with the likelihood-contour comparison (item 1 above) as the centerpiece, or do you want to keep it purely empirical (just the noise-replicate scatter + semi-convergence curves, no explicit likelihood surface)?

*(The user then ran a few local commands — enabling voice input, connecting the IDE to PyCharm, checking `/context` twice — with no accompanying message, so I did not respond.)*

---

## 2. Building the script

**User:**
> we'll use an non-normalized "mixing" matrix (accounting for different exposure). Make the normalizatio for 1 pixel 10x the other. Use .py script. likelihood good.

*I designed H as a "response fractions" matrix (columns summing to 1) multiplied by a per-pixel exposure vector (1× and 10×), so the exposure asymmetry is explicit and separable in the code. I wrote `richardson_lucy_toy.py` with the RL update, a direct-inverse comparison, an exact Poisson-log-likelihood grid evaluator, and three figures per case (single-draw trajectory over the likelihood surface, an ensemble scatter of repeated-noise-draw estimates, and bias/variance/MSE-vs-iteration curves). Testing the environment, I found the system Python's NumPy was a broken x86_64 build on this arm64 Mac; I looked for alternatives (pyenv, Homebrew, conda) and found conda available, and was about to test its `base` environment when the user corrected me:*

**User:**
> use conda's cosipy env

*I confirmed `cosipy` had working NumPy/Matplotlib, ran the script there, and inspected the printed statistics. At moderate counts, RL and the direct matrix inverse agreed almost exactly, as expected for a square invertible system. At low counts they diverged much more than expected. I chased this down with an extended convergence test (up to 30,000 iterations) and found it wasn't a slow-convergence issue — it was structural: roughly 20% of low-count draws want a direct-inverse solution with a negative component, which is unphysical, and RL (multiplicative, so it can approach but never cross zero) simply cannot reproduce that. I added a console diagnostic reporting the fraction of draws where this happens, documented the mechanism in the script's docstring, fixed a figure-title clipping issue, and reran to produce the first set of figures.*

---

## 3. Why doesn't the bias converge to zero?

**User:**
> why does the bias not converge to 0 when the iteration go to inf?

*I explained that RL converges to the maximum-likelihood estimate for one dataset, not to the true value — and that at moderate counts that estimator is exactly the linear inverse, which is provably unbiased (a linear function of Poisson data has exact expectation equal to the truth). Persistent bias only survives where the non-negativity constraint is actually binding, i.e. the low-count case.*

**User** then shared a plot (the moderate-count bias/variance/MSE figure) with no additional text — the visible bias curve there looked non-zero even at convergence, seemingly at odds with what I'd just said.

*I re-examined this quantitatively. The original ensemble used only 2,000 replicates, computed via an unvectorized per-replicate Python loop — far too slow to push higher and too noisy to resolve a true bias of ~0 from sampling noise in the bias estimate itself. I vectorized `rl_trajectory` and `direct_inverse` to run whole ensembles at once, tested with up to 2 million replicates, and found two genuinely different effects: a real, large, statistically significant transient bias mid-iteration (from RL's nonlinear early dynamics, unrelated to the non-negativity constraint), and a converged-value bias that was consistent with zero once measured precisely enough. I raised the default replicate count to 50,000 and added a shaded ±2 standard-error band to the bias panel so the plot itself shows whether an apparent bias is statistically real or just noise in the estimate.*

---

## 4. Correlation and the tilt

**User:**
> measure the correlation and add a straigh line to scatter plot to see the tilt along the ellipse axis

*I added a `principal_axis()` helper computing the Pearson correlation and the major-axis direction of the point cloud, drew that axis as a line through the ensemble scatter plot, and printed the correlation coefficient (for both RL and the direct inverse) to the console summary.*

---

## 5. Three additions: mixing-matrix plot, mean-likelihood panel, multi-draw trajectories

**User:**
> Add the following: 1. Mixing matrix plot (including exposure) 2. Mean likelihod plot to the convergence curves 3. Plot the trajectory for 10 random cases, not just one draw

*I added a standalone figure (generated once, since H is shared across cases) showing the response-fraction matrix, the resulting H, and per-pixel exposure as a bar chart. I added a `poisson_loglikelihood` function (a pointwise/batched counterpart to the existing grid evaluator) and a fourth panel on the convergence figure: mean log-likelihood of the RL estimate vs. iteration, with a dashed reference line for the likelihood at the true x* — RL is likelihood-ascent by construction, so this rises monotonically, and the gap above the reference line is "fitting the noise" made numeric. For the trajectory request, I initially overlaid 10 draws' RL paths on one shared likelihood-at-mean-data background.*

---

## 6. Trajectory figure redesign

**User:**
> I don't want to overlay multiple trajectories over the likelihood at the mean. I want the same as before for multiple draws, each on it's own plot, each with it's own trajectory and it's corresponding likelihood. The rest is fine.

*I reverted to a small-multiples design: one subplot per draw, each computing and showing that draw's own likelihood surface, its own RL path, its own final estimate, and its own direct-inverse marker (restored — it had been dropped in the overlay version), arranged in a grid with one shared legend.*

---

## 7. Grid size and zoom

**User:**
> Use 9 draws and a 3x3 plot grid instead. Zoom in so the trajectory is easier to see (x and y axis don't need to be the same. x axis is fine, but adjust y axis, specially for the moderate case)

*I switched to 9 draws in a 3×3 grid, and extended `make_grid` to accept an independent y-axis range. The y-range is now computed from the actual spread of the plotted trajectory/direct-inverse/x* points (padded and shared across the 9 panels), while the x-axis keeps its original full range — fixing the moderate-count case, where the 10× exposure asymmetry had been squashing the x2 axis into an illegible sliver.*

---

## 8. Slide deck

**User:**
> Put together PDF slides explaining:
> 1. Start explaning the toy model. Explain how this allows you to compute the inverse matrix directly, as well as plot the likelihood of 2D
> 2. Start with the moderate case. Explain the trajectory plots. Conclusion is that RL is correctly converging to inverse matrix, which also matches the maximum likelihood (as expected)
> 3. The show the scatter plot. Vairious things to note here: 1) The spread across x and y are different because of the relative exposure. 2) This spread is approximately the errors that we should assign to the RL result. We know this because this is simulations, but just from RL from real data it's hard to compute 3) Even if we were to assign errors to each pixel perfectly, that doesn't tell you the full picture, since we're missing the correlation (see the tilt) 4) No imagine this with a full image, we need the correlations of all pixels with all pixels! Or, por point sources, at least neighboring bins (to some extend, the CDS complicated this). 5) Some samples at low x1 values do not converge well to the inverse solutions. We'll come back to this in a bit.
> 4. Now show the   convergence plots. Explain how the mean bias has a bump (probably dependent on the initial condition), but that it eventually does converge to 0 (within undertainties of the sample). Variance and MSE converge as expected. More importantly, once you have enough samples, the mean of the likelihood of these samples also plateus (there's no peak)
> 5. Now show the Poisson-regime case, and how this causes a real bias even for a large number of iterations.
> 6. Finally, explain the problem with defining the "optimal" model for a result limiting the number of iteration (as the number of iterations go to infinity, we do approach technically the optimal, it's just that the image looks "weird"/"noisy"/full or artifact because we can't visualize the errors (including all correllations) for a real image a large number of pixels

*I built the deck as a matplotlib-generated PDF (via `PdfPages`) reusing the already-produced figures, rather than depending on LaTeX/pandoc being available. I drafted an 8-slide narrative mapping to the six requested sections, splitting the scatter discussion and the Poisson-regime discussion each across two slides for legibility. I wrote a layout helper that places a title, an image, and bullet text on each slide. Since there was no PDF-viewer tool available, I rendered each slide to a PNG for inspection via a small in-process shim rather than actually writing preview images to disk as part of the deliverable. This caught a real text-overflow bug on the trajectory slide, and revealed that the full 9-panel trajectory figure was too dense to read at slide scale — I added a `ncols` parameter to the trajectory-plotting function so a smaller 4-panel version could be generated specifically for the slide without touching the main reference figure.*

---

## 9. Polish pass

**User:**
> increase the resolution of the images. less verbose. Make the images larger compared to text. Change the takeway: 1. there's nothing to "fix" about RL for a large number of iterations, it's already optimal, the problem is displaying the errors 2. The mean likelihood vs iteration for a large ensample does not peak but plateus, so there's no reason to use it as stopping criterium.

*I raised the figure export resolution from 150 to 300 DPI everywhere. I substantially shortened every slide's bullet text, and reworked the slide-layout logic (higher image-size ceiling, smaller default font) so that — combined with the shorter text — images consistently claim more of each slide. I rewrote the closing slide to state exactly the two requested takeaways. While re-rendering to verify, I found and fixed a second bug: the text-wrapping width had been tuned for the deck's normal font size and was overflowing the slide margin at the larger font size used on the closing slide; wrap width now scales with font size.*

---

## 10. This log

**User:**
> Write a file with all our conversation. Summarize your reasoning and intermediate steps (don't show the commands run), but display my words and your questions to me verbatim
