"""Time-series plots of a simulated trajectory: lean, wheel speed, motor torque, current."""
from __future__ import annotations

import math
import textwrap

import numpy as np


def _limit_lines(ax, values, limit, near=0.4):
    """Draw +/-limit only when the signal comes near it, so small signals stay readable."""
    if math.isfinite(limit) and np.max(np.abs(values)) >= near * limit:
        for s in (-1, 1):
            ax.axhline(s * limit, color="gray", ls="--", lw=0.8)


def plot_trajectory(traj, title="", path=None, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p, t = traj.params, traj.t
    fig, ax = plt.subplots(4, 1, figsize=(9, 9.5), sharex=True, constrained_layout=True)
    fig.suptitle("\n".join(textwrap.wrap(title, 110) + [p.banner]), color="firebrick" if "ILLUSTRATIVE" in p.banner or
                 "REGRESSION" in p.banner else "black", fontsize=11)

    lim = math.degrees(p.theta_max)
    if traj.clamped:
        ax[0].text(0.5, 0.85, "body clamped (theta held at its initial value)", transform=ax[0].transAxes,
                   ha="center", va="center", color="gray")
    ax[0].plot(t, np.degrees(traj.theta), color="C0")
    for s in (-1, 1):
        ax[0].axhline(s * lim, color="gray", ls="--", lw=0.8)
    ax[0].set_ylabel("lean angle [deg]")
    ax[0].set_title(f"lean limit ±{lim:g} deg (dashed); + = lean toward +theta", fontsize=9, loc="left")

    ax[1].plot(t, traj.omega, color="C1")
    _limit_lines(ax[1], traj.omega, p.omega_nl)
    ax[1].set_ylabel("wheel speed [rad/s]")
    ax[1].set_title(f"relative to the body; no-load speed ±{p.omega_nl:.4g} rad/s (dashed when approached)", fontsize=9, loc="left")
    rpm = ax[1].secondary_yaxis("right", functions=(lambda w: w * 30 / math.pi, lambda r: r * math.pi / 30))
    rpm.set_ylabel("[rpm]")

    ax[2].fill_between(t, traj.tau_lo, traj.tau_hi, color="C2", alpha=0.15, step="post",
                       label="achievable (current and back-EMF limits)")
    if traj.mode == "torque":
        ax[2].plot(t, traj.u, color="k", ls="--", lw=1, drawstyle="steps-post", label="commanded")
    ax[2].plot(t, traj.tau_m, color="C2", label="applied")
    ax[2].set_ylabel("motor torque [N m]")
    ax[2].legend(fontsize=8, loc="best")
    if traj.saturated.any():
        sat = np.ma.masked_where(~traj.saturated, traj.tau_m)
        ax[2].plot(t, sat, color="red", lw=2.5, alpha=0.6, label="saturated")
        ax[2].legend(fontsize=8, loc="best")

    ax[3].plot(t, traj.current, color="C3", label="current")
    _limit_lines(ax[3], traj.current, p.I_max)
    ax[3].set_ylabel("current [A]")
    ax[3].set_xlabel("time [s]")
    ax[3].set_title(f"driver current limit ±{p.I_max:g} A (dashed when approached)", fontsize=9, loc="left")
    if traj.mode == "voltage":
        d = ax[3].twinx()
        d.plot(t, traj.u, color="k", ls="--", lw=1, drawstyle="steps-post")
        d.set_ylabel("PWM duty (dashed)")
        d.set_ylim(-1.1, 1.1)
    for a in ax:
        a.grid(alpha=0.3)
    if path:
        fig.savefig(path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
    return fig
