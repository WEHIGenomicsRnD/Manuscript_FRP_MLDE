"""Shared plotting style helpers."""

import matplotlib.pyplot as plt
import seaborn as sns


def set_global_plot_style() -> None:
    """Apply the repository's default seaborn and matplotlib style."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.2)
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["axes.labelsize"] = 19.2
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["xtick.labelsize"] = 14
    plt.rcParams["ytick.labelsize"] = 14
    plt.rcParams["axes.grid"] = True
    plt.rcParams["axes.grid.axis"] = "y"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.alpha"] = 0.5


__all__ = ["set_global_plot_style"]