"""Figures for episodes and scenario summaries. Every figure carries the illustrative banner."""
from __future__ import annotations

import math

import numpy as np

BANNER = "SIMULATION - ILLUSTRATIVE PARAMETERS AND SENSOR/ACTUATOR SETTINGS - NOT PROTOTYPE DATA"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_episodes(results, title, path, theta_max, omega_nl, i_max):
    """Overlay of episodes (e.g. LQR vs PD on the same seed): lean, wheel speed, action, current."""
    plt = _plt()
    fig, ax = plt.subplots(4, 1, figsize=(9, 9.5), sharex=True, constrained_layout=True)
    fig.suptitle(f"{title}\n{BANNER}", color="firebrick", fontsize=10)
    for k, r in enumerate(results):
        c = f"C{k}"
        lab = r.controller
        ax[0].plot(r.t, np.degrees(r.theta), color=c, label=f"{lab} true")
        ax[0].plot(r.t, np.degrees(r.theta_meas), color=c, lw=0.5, alpha=0.5, label=f"{lab} measured")
        ax[1].plot(r.t, r.omega, color=c, label=lab)
        ax[2].plot(r.t[1:], r.action, color=c, lw=0.8, label=f"{lab} action")
        ax[3].plot(r.t[1:], r.current, color=c, lw=0.8, label=lab)
        if r.terminated:
            ax[0].plot(r.t[-1], math.degrees(r.theta[-1]), "x", color=c, ms=10)
    for s in (-1, 1):
        ax[0].axhline(s * math.degrees(theta_max), color="gray", ls="--", lw=0.8)
        ax[2].axhline(s, color="gray", ls="--", lw=0.8)
        ax[3].axhline(s * i_max, color="gray", ls="--", lw=0.8)
    ax[0].set_ylabel("lean [deg]")
    ax[1].set_ylabel("wheel speed [rad/s]")
    ax[1].set_title(f"nominal no-load speed {omega_nl:.0f} rad/s", fontsize=9, loc="left")
    ax[2].set_ylabel("action (duty)")
    ax[3].set_ylabel("current [A]")
    ax[3].set_xlabel("time [s]")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7, loc="best")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_sweep(x, series: dict, xlabel, ylabel, title, path, refs: dict | None = None):
    """Line plot of a metric against a swept variable for several controllers (+ reference lines)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
    fig.suptitle(f"{title}\n{BANNER}", color="firebrick", fontsize=9)
    for k, (name, y) in enumerate(series.items()):
        ax.plot(x, y, "o-", color=f"C{k}", label=name)
    for k, (name, y) in enumerate((refs or {}).items()):
        ax.plot(x, y, ls="--", color=f"C{k + 5}", label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)
