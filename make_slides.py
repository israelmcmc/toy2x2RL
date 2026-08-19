"""
Build slides.pdf: a slide deck walking through the 2x2 Richardson-Lucy toy
model and what it demonstrates about statistical artifacts in RL
reconstructions. Reuses the PNGs already produced by richardson_lucy_toy.py
(run that first) -- this script only lays them out with explanatory text,
it does not recompute anything, EXCEPT for one small "mini" trajectory
figure (see build_slide_assets) sized specifically for slide legibility.
"""

import textwrap
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import richardson_lucy_toy as rl

HERE = Path(__file__).parent
FIGURES_DIR = HERE / "figures"
OUTPUT_PDF = HERE / "slides.pdf"

SLIDE_SIZE = (13.33, 7.5)  # 16:9, inches
WRAP_WIDTH = 100     # characters, tuned for BASE_FONTSIZE -- scaled per-slide below
BASE_FONTSIZE = 12
TITLE_FONTSIZE = 20
CONTENT_TOP_FRAC = 0.86     # top of the content area, just below the title
CONTENT_BOTTOM_FRAC = 0.06  # bottom margin
MAX_IMG_WIDTH_FRAC = 0.92
IMG_TEXT_GAP_IN = 0.18


def build_slide_assets():
    """The main 3x3, 9-draw trajectory figure is too dense to read once
    shrunk to slide size. Build a 1x4-draw version (a single wide row, not
    a square grid -- fits a 16:9 slide's aspect much better) at the same
    zoomed-y-axis logic, purely for the slide -- doesn't touch the primary
    reference figure."""
    x_star = rl.CASES["moderate_counts"]
    rng = np.random.default_rng(rl.RNG_SEED)
    d_mean = rl.H @ x_star
    x0 = rl.flat_initial_guess(x_star, rl.H)
    d_batch = rng.poisson(d_mean[np.newaxis, :], size=(4, 2)).astype(float)
    traj_batch = rl.rl_trajectory(d_batch, rl.H, x0, rl.N_ITER_TRAJECTORY)
    direct_batch = rl.direct_inverse(d_batch, rl.H)
    rl.plot_trajectories("moderate_counts", x_star, d_batch, traj_batch, direct_batch,
                          FIGURES_DIR, ncols=4, filename_suffix="_mini")


def add_title_slide(pdf, title, subtitle):
    fig = plt.figure(figsize=SLIDE_SIZE)
    fig.text(0.5, 0.56, title, ha="center", va="center", fontsize=28, fontweight="bold")
    fig.text(0.5, 0.44, subtitle, ha="center", va="center", fontsize=15, color="0.3")
    pdf.savefig(fig)
    plt.close(fig)


def add_slide(pdf, page_num, n_pages, title, bullets, image_path=None,
              fontsize=12, bullet_gap="\n\n",
              max_img_height_frac=0.78, min_img_height_frac=0.3):
    """One slide: title at top; an (optional) image sized to fill whatever
    vertical space is left AFTER reserving exactly enough room for the
    bullet text (computed from wrapped line count), capped to
    [min_img_height_frac, max_img_height_frac] of the slide height; bullets
    fill the rest. This adapts to how much text a given slide has, instead
    of a fixed image/text split that leaves short-text slides with a
    needlessly small image and long-text slides with clipped text."""
    fig = plt.figure(figsize=SLIDE_SIZE)
    fig_w_in, fig_h_in = SLIDE_SIZE
    fig.text(0.06, 0.94, title, ha="left", va="top", fontsize=TITLE_FONTSIZE, fontweight="bold")

    content_top_in = CONTENT_TOP_FRAC * fig_h_in
    content_bottom_in = CONTENT_BOTTOM_FRAC * fig_h_in

    # Wrap width scales inversely with font size -- WRAP_WIDTH characters at
    # BASE_FONTSIZE occupy a fixed physical width, so a larger fontsize needs
    # fewer characters per line to stay within the same slide margins.
    wrap_width = max(20, round(WRAP_WIDTH * BASE_FONTSIZE / fontsize))
    wrapped = [textwrap.fill(b, width=wrap_width, subsequent_indent="   ") for b in bullets]
    combined_text = bullet_gap.join(wrapped)
    n_lines = combined_text.count("\n") + 1
    line_height_in = fontsize * 1.4 / 72.0
    text_h_in = n_lines * line_height_in + 0.15

    if image_path is not None:
        img = plt.imread(FIGURES_DIR / image_path)
        img_h_px, img_w_px = img.shape[0], img.shape[1]
        aspect = img_w_px / img_h_px

        available_h_in = content_top_in - content_bottom_in
        img_h_in = available_h_in - text_h_in - IMG_TEXT_GAP_IN
        img_h_in = max(min_img_height_frac * fig_h_in,
                        min(img_h_in, max_img_height_frac * fig_h_in))
        img_w_in = img_h_in * aspect
        max_w_in = MAX_IMG_WIDTH_FRAC * fig_w_in
        if img_w_in > max_w_in:
            img_w_in = max_w_in
            img_h_in = img_w_in / aspect

        left_in = (fig_w_in - img_w_in) / 2
        img_bottom_in = content_top_in - img_h_in
        ax_img = fig.add_axes((left_in / fig_w_in, img_bottom_in / fig_h_in,
                                img_w_in / fig_w_in, img_h_in / fig_h_in))
        ax_img.imshow(img)
        ax_img.axis("off")
        text_top_in = img_bottom_in - IMG_TEXT_GAP_IN
    else:
        text_top_in = content_top_in

    ax_text = fig.add_axes((0.06, content_bottom_in / fig_h_in, 0.88,
                             (text_top_in - content_bottom_in) / fig_h_in))
    ax_text.axis("off")
    ax_text.text(0, 1, combined_text, ha="left", va="top", fontsize=fontsize,
                 linespacing=1.4, transform=ax_text.transAxes)

    fig.text(0.97, 0.03, f"{page_num} / {n_pages}", ha="right", va="bottom",
              fontsize=9, color="0.5")
    pdf.savefig(fig)
    plt.close(fig)


SLIDES = [
    dict(
        title="The Toy Model: 2 Pixels, 2 Bins",
        image_path="0_mixing_matrix.png",
        bullets=[
            "x = (x1, x2): pixel fluxes. d = (d1, d2): bin counts. "
            "E[d] = H x, d_j ~ Poisson, independent per bin.",

            "H = response fractions × per-pixel exposure (unnormalized) — "
            "pixel 2 has 10x pixel 1's exposure.",

            "2x2 and invertible ⇒ two things a real image never gets: a closed-form "
            "inverse x = H⁻¹d, and a full 2D likelihood we can just plot.",
        ],
    ),
    dict(
        title="Moderate Counts: RL Converges to the Inverse — and to the MLE",
        image_path="moderate_counts_1_trajectories_mini.png",
        max_img_height_frac=0.72,
        bullets=[
            "Each panel: one draw's own likelihood surface, RL's path (white), "
            "final estimate (star).",

            "RL's estimate lands exactly on the likelihood peak AND on H⁻¹d — "
            "they coincide. Expected: with square invertible H, the direct inverse "
            "IS the MLE, and RL climbs straight to it.",
        ],
    ),
    dict(
        title="The Ensemble Scatter (1/2): What Determines the Spread",
        image_path="moderate_counts_2_ensemble_scatter.png",
        max_img_height_frac=0.72,
        bullets=[
            "1. x1's spread is much wider than x2's — the 10x exposure difference "
            "(more exposure → tighter estimate).",

            "2. That spread ≈ the error we'd assign to RL — but we only know it "
            "here from repeated simulation. A single real run gives no such estimate.",
        ],
    ),
    dict(
        title="The Ensemble Scatter (2/2): What's Still Missing",
        image_path="moderate_counts_2_ensemble_scatter.png",
        max_img_height_frac=0.6,
        bullets=[
            "3. The cloud is tilted (ρ ≈ -0.45): x1/x2 errors are CORRELATED — "
            "independent error bars miss this.",

            "4. A real image needs the full pixel-pixel covariance, not just "
            "per-pixel variance — at minimum, neighboring-bin correlations.",

            "5. At low x1, some draws already miss the naive inverse — a preview "
            "of the low-count case.",
        ],
    ),
    dict(
        title="Bias / Variance / MSE / Likelihood vs. Iteration (Moderate Counts)",
        image_path="moderate_counts_3_semiconvergence.png",
        max_img_height_frac=0.62,
        bullets=[
            "Bias bumps mid-iteration (real, from the flat start), then relaxes to "
            "~0 by convergence — within the ±2σ band.",

            "Variance/MSE rise from 0 and plateau, as expected.",

            "Mean log-likelihood also just rises and plateaus — no peak. RL never "
            "decreases the likelihood (EM), so it can't overshoot the way bias does.",
        ],
    ),
    dict(
        title="The Poisson Regime (1/2): The Non-Negativity Wall",
        image_path="low_counts_2_ensemble_scatter.png",
        max_img_height_frac=0.72,
        bullets=[
            "At low counts, ~20% of draws want a negative H⁻¹d. RL can't go "
            "negative, so it piles up on the x ≥ 0 boundary.",

            "Same effect as the earlier scatter slide — now dominant, not rare.",
        ],
    ),
    dict(
        title="The Poisson Regime (2/2): A Bias That Doesn't Go Away",
        image_path="low_counts_3_semiconvergence.png",
        max_img_height_frac=0.62,
        bullets=[
            "The bias curve does NOT return to zero — it plateaus outside the "
            "±2σ band, however long you iterate.",

            "Not a convergence problem: it's structural, from the non-negativity "
            "constraint at low signal-to-noise.",
        ],
    ),
    dict(
        title="The Takeaway",
        image_path=None,
        fontsize=18,
        bullets=[
            "1.  There's nothing to \"fix\" about RL at high iteration counts — "
            "it's already optimal. The real problem is that we have no way to "
            "display the errors that come with it.",

            "2.  The mean log-likelihood over a large ensemble doesn't peak — it "
            "plateaus. So it can't be used as a stopping criterion: there's no "
            "point where it turns over to tell you to stop.",
        ],
    ),
]


def main():
    build_slide_assets()
    n_pages = len(SLIDES) + 1  # + title slide
    with PdfPages(OUTPUT_PDF) as pdf:
        add_title_slide(
            pdf,
            "Richardson–Lucy Deconvolution",
            "Statistical artifacts in a 2×2 toy model — why a single "
            "reconstruction is one point estimate, not the answer",
        )
        for i, slide in enumerate(SLIDES, start=2):
            add_slide(pdf, i, n_pages, **slide)
    print(f"saved {OUTPUT_PDF} ({n_pages} pages)")


if __name__ == "__main__":
    main()
