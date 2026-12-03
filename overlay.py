"""
    Overlays the data from two different datasets.

    python3 adc_vs_channel_ana.py data/*.csv -ped pedestals.csv \
        -plots plots/ -conf config_example.toml -cache cache/run.parquet
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as tck
import pandas as pd
import numpy as np
import warnings
from scipy.optimize import OptimizeWarning

from base_analysis import BaseAnalysis, isdir, ADC_CLEAN, CHANNEL_HITS
from fits import fit_peak, spike_mask
from plot_helpers import clean_adc, plot_adc


class Overlay(BaseAnalysis):
    DEFAULTS = {**BaseAnalysis.DEFAULTS, "update_config": False}
    # plot() writes ch_to_x to the config, so a change of it must not count as a new setting here
    PLOT_KEYS = BaseAnalysis.PLOT_KEYS

    # Contains the data per position basically
    def plot(self) -> None:
        # Define subdirs
        