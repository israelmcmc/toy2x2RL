"""
Toy 2-pixel / 2-bin Richardson-Lucy deconvolution.

The whole "image" is a length-2 vector x = (x1, x2) (true pixel fluxes) and the
whole "data" is a length-2 vector d = (d1, d2) (observed Poisson counts), related
by a fixed 2x2 mixing/response matrix H:

    E[d] = H @ x        d_j ~ Poisson(E[d]_j), independent per bin

Because there is no spatial convolution and only two bins, there are no
boundary effects and no ringing/edge artifacts to worry about. The only
"artifact" this script is built to demonstrate is a purely statistical one:

    Richardson-Lucy (RL) is the EM fixed-point iteration for the Poisson
    maximum-likelihood estimate of x given d. Its output for one dataset is a
    single point in (x1, x2) space. It carries no information about how much
    that point would move if you re-ran the experiment with a fresh noise
    draw. This script makes that spread visible directly, three ways:

      1. Trajectory figure: for ONE noisy draw, the exact Poisson
         log-likelihood surface over (x1, x2) is plotted (cheap here because
         there are only two unknowns) together with the RL iteration path
         converging onto its peak, the true x*, and the naive linear-inverse
         estimate H^-1 d.
      2. Ensemble scatter: RL is re-run to convergence on many independent
         Poisson draws of d (same true x*, same H). The resulting cloud of
         point estimates is plotted against the likelihood contour computed
         at the mean data -- the empirical scatter should trace the same
         shape as the analytic curvature.
      3. Semi-convergence curves: bias, variance, and MSE of the RL estimate
         per pixel, tracked across iteration number (not just at
         convergence), over the same ensemble. This shows the classic
         bias/variance trade as a function of how long you iterate.

Note on RL vs. the naive direct inverse H^-1 d: with 2 pixels and 2 bins the
system is square and invertible, so WHENEVER H^-1 d happens to be
non-negative, it exactly equals the (unconstrained) Poisson MLE, and RL run
to convergence lands on that same point -- there is nothing for RL's
iterative machinery to add over one linear solve. The two estimators only
diverge when H^-1 d has a negative component, which is unphysical and can
only be produced by the naive inverse, never by RL (multiplicative updates
can approach but never cross zero). At low counts this happens often enough
to matter: run_case() reports what fraction of replicate draws hit this
case, and that fraction is itself a direct, quantitative measure of how much
the non-negativity constraint -- not smoothing, not regularization -- is
biasing the reconstruction relative to a naive linear fit.

A subtlety in the bias/variance/MSE-vs-iteration figure (item 3): the bias
curve is NOT monotonically decaying to zero even at moderate counts, where
the constraint above is essentially never active. There are two genuinely
different reasons a nonzero bias can show up on that plot, and they behave
oppositely as N_REPLICATES grows:
  - Mid-trajectory (before RL has converged), the estimate is a NONLINEAR
    function of the noisy data, so it can have a real, nonzero expected
    bias relative to x* even with zero probability of hitting the
    non-negativity constraint -- this is an ordinary Jensen's-inequality
    effect of feeding noisy data through a nonlinear map. It is large,
    reproducible, and does NOT shrink as you add more replicates.
  - At full convergence (large iteration count), the estimate is -- almost
    always, at moderate counts -- exactly H^-1 d, which is EXACTLY unbiased
    (E[H^-1 d] = x*, a linear-algebra identity, not an approximation). Any
    nonzero bias visible there is Monte Carlo noise in the *estimate of the
    bias itself* from a finite ensemble, and DOES shrink (as
    1/sqrt(N_REPLICATES)) as more replicates are used.
  The shaded +/-2 standard-error band on the bias panel is what lets you
  tell these apart on the plot: a plateau that stays inside the band is
  consistent with a true bias of zero (moderate counts); a plateau that
  sits far outside the band even at very large N_REPLICATES is a genuine,
  persistent bias (low counts, driven by the non-negativity constraint
  described above).

The mixing matrix H is deliberately built as an UNNORMALIZED matrix: columns
do not sum to 1. Column j's sum is the total sensitivity/exposure to image
pixel j, and it is set 10x higher for pixel 2 than pixel 1 -- e.g. pixel 2
was observed with 10x the exposure of pixel 1. Two true images with EQUAL
flux in both pixels are used, so any difference in how noisy/biased the two
pixels' reconstructions look is coming purely from the exposure asymmetry
baked into H, not from a difference in the underlying scene.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

# Response fractions: how a unit of flux from image pixel j splits across the
# two data bins. Columns sum to 1 here -- the exposure asymmetry is applied
# separately below, so this matrix alone is a "normalized" mixing matrix.
RESPONSE_FRACTIONS = np.array([
    [0.9, 0.2],
    [0.1, 0.8],
])

# Relative exposure/sensitivity for each image pixel. Pixel 2 is observed
# with 10x the exposure of pixel 1.
EXPOSURE = np.array([1.0, 10.0])

# Unnormalized mixing matrix: H[:, j] = RESPONSE_FRACTIONS[:, j] * EXPOSURE[j].
# Column sums are EXPOSURE, i.e. (1, 10) -- this is what the RL update's
# per-pixel normalization (H.sum(axis=0)) divides by, so the 10x exposure
# difference directly controls how strongly each pixel's correction is damped.
H = RESPONSE_FRACTIONS * EXPOSURE[np.newaxis, :]

# True images to deconvolve. Equal flux in both pixels in every case, so any
# asymmetry in the results is purely from the exposure difference in H.
CASES = {
    "moderate_counts": np.array([50.0, 50.0]),
    "low_counts": np.array([3.0, 3.0]),
}

N_ITER_CONVERGED = 300      # iterations treated as "converged" for scatter/summary
N_ITER_TRAJECTORY = 60      # iterations shown in the single-draw trajectory plot
N_ITER_SWEEP = 150          # max iteration tracked in the bias/variance curves
# Independent Poisson draws for the ensemble stats. Needs to be large: at
# moderate counts the converged RL bias is genuinely ~0 (see module
# docstring), and resolving "genuinely ~0" from "small but real" requires
# enough replicates that the bias estimate's own standard error
# (~sqrt(variance/N_REPLICATES)) is well below the effects being compared.
N_REPLICATES = 50_000
RNG_SEED = 0

OUTPUT_DIR = Path(__file__).parent / "figures"

EPS = 1e-12  # guards against divide-by-zero / log(0) at the grid edge


# --------------------------------------------------------------------------
# Core RL mechanics
# --------------------------------------------------------------------------

def rl_trajectory(d: np.ndarray, H: np.ndarray, x0: np.ndarray, n_iter: int) -> np.ndarray:
    """Run n_iter Richardson-Lucy updates, returning the full path(s).

    d of shape (2,) is treated as ONE dataset: returns traj of shape
    (n_iter + 1, 2). d of shape (N, 2) runs all N datasets in parallel
    (vectorized, all starting from the same x0): returns traj of shape
    (n_iter + 1, N, 2). Batching this way (rather than looping over
    replicates in Python) is what makes million-replicate Monte Carlo runs
    practical for the bias/variance diagnostics below.
    """
    single = (d.ndim == 1)
    d2 = np.atleast_2d(d)  # (N, 2)
    n_datasets = d2.shape[0]
    sensitivity = H.sum(axis=0)  # per-pixel normalization, shape (2,)
    x = np.broadcast_to(x0, (n_datasets, x0.shape[0])).copy()
    traj = np.empty((n_iter + 1, n_datasets, x0.shape[0]))
    traj[0] = x
    for k in range(n_iter):
        Hx = np.maximum(x @ H.T, EPS)     # (N, 2)
        ratio = d2 / Hx                    # (N, 2)
        x = x * (ratio @ H) / sensitivity  # (N, 2)
        traj[k + 1] = x
    return traj[:, 0, :] if single else traj


def direct_inverse(d: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Naive unregularized estimate: solve d = H x exactly (no noise model,
    no non-negativity constraint). Used as a contrast to RL. Accepts a
    single d (shape (2,)) or a batch (shape (N, 2))."""
    single = (d.ndim == 1)
    d2 = np.atleast_2d(d)
    x = np.linalg.solve(H, d2.T).T
    return x[0] if single else x


def principal_axis(points: np.ndarray):
    """Correlation and major (largest-variance) axis of a 2D point cloud's
    covariance ellipse, e.g. the tilt visible in the ensemble scatter plot.

    Returns (mean, direction, half_length, corr):
      mean        -- (2,) centroid of the points
      direction   -- (2,) unit vector along the major axis
      half_length -- scalar, sqrt of the major-axis eigenvalue (1 std dev)
      corr        -- Pearson correlation coefficient between the two columns
    """
    mean = points.mean(axis=0)
    cov = np.cov(points, rowvar=False)
    corr = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    eigvals, eigvecs = np.linalg.eigh(cov)  # ascending order
    major = np.argmax(eigvals)
    direction = eigvecs[:, major]
    half_length = np.sqrt(eigvals[major])
    return mean, direction, half_length, corr


def poisson_loglikelihood_grid(x1_grid: np.ndarray, x2_grid: np.ndarray,
                                H: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Exact Poisson log-likelihood (dropping the d! normalization constant,
    which doesn't depend on x) evaluated over a meshgrid of (x1, x2)."""
    lam1 = H[0, 0] * x1_grid + H[0, 1] * x2_grid
    lam2 = H[1, 0] * x1_grid + H[1, 1] * x2_grid
    lam1 = np.maximum(lam1, EPS)
    lam2 = np.maximum(lam2, EPS)
    return (d[0] * np.log(lam1) - lam1) + (d[1] * np.log(lam2) - lam2)


def flat_initial_guess(x_star: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Deterministic, data-independent starting point for RL: the same total
    count budget (H @ x_star, i.e. the TRUE mean data -- not any one noisy
    draw) split evenly across pixels. Using a fixed x0 (not derived from the
    replicate's own noisy data) is what makes the bias/variance-vs-iteration
    comparison across replicates meaningful -- otherwise the "variance" would
    partly be variance in the starting point rather than in the estimator."""
    total = (H @ x_star).sum()
    return np.full(x_star.shape[0], total / H.sum())


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

def make_grid(x_star: np.ndarray, n_points: int = 300):
    grid_max = 3.5 * x_star.max()
    grid_min = 1e-3
    x1 = np.linspace(grid_min, grid_max, n_points)
    x2 = np.linspace(grid_min, grid_max, n_points)
    return np.meshgrid(x1, x2)


def plot_trajectory(case_name: str, x_star: np.ndarray, d: np.ndarray,
                     traj: np.ndarray, x_direct: np.ndarray, out_dir: Path):
    X1, X2 = make_grid(x_star)
    ll = poisson_loglikelihood_grid(X1, X2, H, d)
    ll_rel = ll - ll.max()  # relative log-likelihood, peak at 0

    fig, ax = plt.subplots(figsize=(6.5, 6))
    levels = np.linspace(-20, 0, 21)
    cf = ax.contourf(X1, X2, ll_rel, levels=levels, cmap="viridis", extend="min")
    fig.colorbar(cf, ax=ax, label="log-likelihood relative to peak")

    ax.plot(traj[:, 0], traj[:, 1], "-o", color="white", markersize=3,
            linewidth=1, alpha=0.85, label=f"RL path ({len(traj) - 1} iters)")
    ax.plot(*traj[0], "s", color="white", markersize=8, markeredgecolor="black",
            label="start (flat guess)")
    ax.plot(*traj[-1], "*", color="orange", markersize=16, markeredgecolor="black",
            label="RL estimate")
    ax.plot(*x_star, "P", color="red", markersize=13, markeredgecolor="black",
            label="true x*")
    ax.plot(*x_direct, "X", color="deepskyblue", markersize=12, markeredgecolor="black",
            label="direct inverse H⁻¹d")

    ax.set_xlabel("x1 (pixel 1, exposure ×1)")
    ax.set_ylabel("x2 (pixel 2, exposure ×10)")
    ax.set_title(f"{case_name}: likelihood surface for one noisy draw\n"
                 f"d = ({d[0]:.0f}, {d[1]:.0f})")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    path = out_dir / f"{case_name}_1_trajectory.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path}")


def plot_ensemble_scatter(case_name: str, x_star: np.ndarray,
                           rl_final: np.ndarray, direct_final: np.ndarray,
                           out_dir: Path):
    d_mean = H @ x_star
    X1, X2 = make_grid(x_star)
    ll = poisson_loglikelihood_grid(X1, X2, H, d_mean)
    ll_rel = ll - ll.max()

    mean, direction, half_length, corr = principal_axis(rl_final)
    corr = float(corr)
    # Line segment spanning +/-3 std along the major axis, through the
    # cloud's own centroid -- shows the tilt (correlation) the ellipse-shaped
    # contours/scatter have from the off-diagonal cross-talk terms in H.
    span = 3 * half_length
    line_pts = np.stack([mean - span * direction, mean + span * direction])

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.contour(X1, X2, ll_rel, levels=[-9, -4, -1], colors="gray",
               linewidths=1, linestyles="--")
    ax.scatter(direct_final[:, 0], direct_final[:, 1], s=8, alpha=0.25,
               color="deepskyblue", label="direct inverse (per draw)")
    ax.scatter(rl_final[:, 0], rl_final[:, 1], s=8, alpha=0.25,
               color="orange", label=f"RL estimate ({N_ITER_CONVERGED} iters, per draw)")
    ax.plot(line_pts[:, 0], line_pts[:, 1], "-", color="black", linewidth=1.5,
            label=f"RL cloud principal axis (ρ = {corr:.3f})", zorder=4)
    ax.plot(*x_star, "P", color="red", markersize=15, markeredgecolor="black",
            label="true x*", zorder=5)

    ax.set_xlabel("x1 (pixel 1, exposure ×1)")
    ax.set_ylabel("x2 (pixel 2, exposure ×10)")
    ax.set_title(f"{case_name}: spread of point estimates across "
                 f"{rl_final.shape[0]} independent noise draws\n"
                 f"(dashed contours: log-likelihood at mean data, "
                 f"relative to peak)", fontsize=11)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    path = out_dir / f"{case_name}_2_ensemble_scatter.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path}")


def plot_semiconvergence(case_name: str, x_star: np.ndarray,
                          all_traj: np.ndarray, out_dir: Path):
    """all_traj has shape (N_ITER_SWEEP + 1, N_REPLICATES, 2)."""
    n_iter_p1, n_replicates, _ = all_traj.shape
    iters = np.arange(n_iter_p1)
    bias = all_traj.mean(axis=1) - x_star[np.newaxis, :]        # (n_iter+1, 2)
    variance = all_traj.var(axis=1)                              # (n_iter+1, 2)
    mse = bias**2 + variance
    # Standard error of the bias ESTIMATE itself (finite-replicate Monte
    # Carlo noise) -- shaded as a +/-2 SE band so a plateau consistent with
    # zero is visually distinguishable from a genuine nonzero bias.
    bias_se = np.sqrt(variance / n_replicates)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    pixel_labels = ["x1 (exposure ×1)", "x2 (exposure ×10)"]
    colors = ["tab:blue", "tab:red"]

    for i, label in enumerate(pixel_labels):
        axes[0].plot(iters[1:], bias[1:, i], color=colors[i], label=label)
        axes[0].fill_between(iters[1:], bias[1:, i] - 2 * bias_se[1:, i],
                              bias[1:, i] + 2 * bias_se[1:, i],
                              color=colors[i], alpha=0.15, linewidth=0)
        axes[1].plot(iters[1:], variance[1:, i], color=colors[i], label=label)
        axes[2].plot(iters[1:], mse[1:, i], color=colors[i], label=label)

    for ax, title in zip(axes, ["Bias", "Variance", "MSE"]):
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xscale("log")
        ax.set_xlabel("RL iteration")
        ax.set_title(title)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("estimate − truth")
    axes[0].set_title("Bias (shaded: ±2 SE of the bias estimate)")

    fig.suptitle(f"{case_name}: bias / variance / MSE vs. iteration count "
                 f"({n_replicates} replicate noise draws)")
    fig.tight_layout()
    path = out_dir / f"{case_name}_3_semiconvergence.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path}")


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def run_case(case_name: str, x_star: np.ndarray, rng: np.random.Generator, out_dir: Path):
    print(f"\n=== {case_name}: x* = {tuple(x_star)} ===")
    d_mean = H @ x_star
    x0 = flat_initial_guess(x_star, H)
    print(f"  H = {H.tolist()}")
    print(f"  mean data H@x* = ({d_mean[0]:.2f}, {d_mean[1]:.2f})")
    print(f"  flat initial guess x0 = ({x0[0]:.2f}, {x0[1]:.2f})")

    # --- Figure 1: single-draw trajectory over the exact likelihood surface
    d_single = rng.poisson(d_mean).astype(float)
    traj_single = rl_trajectory(d_single, H, x0, N_ITER_TRAJECTORY)
    x_direct_single = direct_inverse(d_single, H)
    plot_trajectory(case_name, x_star, d_single, traj_single, x_direct_single, out_dir)

    # --- Ensemble: many independent noise draws, all run in parallel
    # (vectorized -- an unvectorized per-replicate Python loop is ~1000x
    # slower and can't reach the replicate counts needed to tell a genuine
    # small bias apart from Monte Carlo noise in the bias *estimate* itself).
    d_ensemble = rng.poisson(d_mean[np.newaxis, :], size=(N_REPLICATES, 2)).astype(float)
    max_iter = max(N_ITER_CONVERGED, N_ITER_SWEEP)
    all_traj = rl_trajectory(d_ensemble, H, x0, max_iter)  # (max_iter+1, N_REPLICATES, 2)
    all_direct = direct_inverse(d_ensemble, H)              # (N_REPLICATES, 2)

    rl_final = all_traj[N_ITER_CONVERGED]

    # --- Figure 2: scatter of converged estimates
    plot_ensemble_scatter(case_name, x_star, rl_final, all_direct, out_dir)

    # --- Figure 3: bias/variance/MSE vs iteration
    plot_semiconvergence(case_name, x_star, all_traj[:N_ITER_SWEEP + 1], out_dir)

    # --- Console summary at convergence
    rl_bias = rl_final.mean(axis=0) - x_star
    rl_var = rl_final.var(axis=0)
    rl_mse = rl_bias**2 + rl_var
    dir_bias = all_direct.mean(axis=0) - x_star
    dir_var = all_direct.var(axis=0)
    dir_mse = dir_bias**2 + dir_var

    frac_negative = (all_direct < 0).any(axis=1).mean()
    _, _, _, rl_corr = principal_axis(rl_final)
    _, _, _, dir_corr = principal_axis(all_direct)
    rl_corr, dir_corr = float(rl_corr), float(dir_corr)

    print(f"  --- at {N_ITER_CONVERGED} iterations, over {N_REPLICATES} replicates ---")
    print(f"  RL      bias={rl_bias}, var={rl_var}, mse={rl_mse}, corr(x1,x2)={rl_corr:.3f}")
    print(f"  direct  bias={dir_bias}, var={dir_var}, mse={dir_mse}, corr(x1,x2)={dir_corr:.3f}")
    print(f"  fraction of draws where H⁻¹d went negative "
          f"(non-negativity constraint forces RL to differ from the direct "
          f"inverse there): {frac_negative:.1%}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    for case_name, x_star in CASES.items():
        run_case(case_name, x_star, rng, OUTPUT_DIR)


if __name__ == "__main__":
    main()
