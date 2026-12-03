import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pathlib

def common_mode_subtraction(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a pedestal subtracted df and applies common mode subtraction
    Has to be done per chip half, the common mode is the median of each run and chip half
    """
    df["chip"] = df["channel"] // 128
    df["shift"] = df.groupby(["run", "chip"])["adc_clean"].transform("median")
    df["adc_clean"] = df["adc_clean"] - df["shift"]
    return df


def remove_empty_channels(df: pd.DataFrame, ALLOWANCE: int, EMPTY_CHANNELS: list[int]) -> pd.DataFrame:
    """Removes the empty channels and every channel within ALLOWANCE of them"""
    bad = np.add.outer(EMPTY_CHANNELS, np.arange(-ALLOWANCE, ALLOWANCE + 1)).ravel()
    return df[~df["channel"].isin(bad)]


def clean_df(
        df: pd.DataFrame,
        pedestals: pd.DataFrame,
        df_id: int,
        subdir: pathlib.Path,
        delay: float,
        sigma_t: float,
        EMPTY_CHANNELS: list[int], 
        ALLOWANCE: int, 
        NOISE_THRESHOLD: float,
        PLOTCHANNEL,
        CHMIN: int,
        CHMAX: int,
        no_selections: bool = False,
        ) -> pd.DataFrame | None:
        df["noise"] = df.groupby("channel")["adc"].transform("std")

        if df_id == PLOTCHANNEL:
            figc, axc = plt.subplots(2,1, gridspec_kw={'height_ratios': [3, 1]})
            axc[0].plot(df["channel"], df["adc"], 'o', ms=2)
            axc[1].plot(df["channel"], df["noise"], '-')
            axc[0].set_ylabel("ADC")
            axc[1].set_ylabel("Noise")
            axc[1].set_xlabel("Channel")
            axc[0].set_title("Raw data")
            for ax in axc:
                ax.grid(axis="x")
            figc.savefig(subdir / "1_raw_adc.png", dpi=150)

        if df.empty:
            print(f"Df {df_id} is empty!")
            return None

        # Subtract pedestals
        df = df.merge(pedestals[["channel", "pedestals"]], on="channel", how="left")
        df["adc_clean"] = df["adc"] - df["pedestals"]
        if df.empty:
            print(f"Df {df_id} is empty after pedestal subtraction!")
            return None
        
        df["noise"] = df.groupby("channel")["adc_clean"].transform("std")

        if df_id == PLOTCHANNEL:
            figc, axc = plt.subplots(2,1, gridspec_kw={'height_ratios': [3, 1]})
            axc[0].plot(df["channel"], df["adc_clean"], 'o', ms=2)
            axc[1].plot(df["channel"], df["noise"], '-')
            axc[0].set_ylabel("ADC")
            axc[1].set_ylabel("Noise")
            axc[1].set_xlabel("Channel")
            for ax in axc:
                ax.grid(axis="x")
            axc[0].set_title("Pedestal subtraction")
            figc.savefig(subdir / "2_pedestal_sub.png", dpi=150)

        # Remove empty and noisy channels
        df["chip"] = df["channel"] // 128
        df = remove_empty_channels(df, ALLOWANCE, EMPTY_CHANNELS)

        if df_id == PLOTCHANNEL:
            figc, axc = plt.subplots(2,1, gridspec_kw={'height_ratios': [3, 1]})
            axc[0].plot(df["channel"], df["adc_clean"], 'o', ms=2)
            axc[1].plot(df["channel"], df["noise"], '-')
            axc[0].set_ylabel("ADC")
            axc[1].set_ylabel("Noise")
            axc[1].set_xlabel("Channel")
            for ax in axc:
                ax.grid(axis="x")
            axc[0].set_title("Noisy channel subtraction")
            figc.savefig(subdir / "3_noisy_channels.png", dpi=150)

        # Subtract common mode
        df = common_mode_subtraction(df)
        # Important to recalculate noise after correction
        df["noise"] = df.groupby("channel")["adc_clean"].transform("std")

        if df_id == PLOTCHANNEL:
            figc, axc = plt.subplots(2,1, gridspec_kw={'height_ratios': [3, 1]})
            axc[0].plot(df["channel"], df["adc_clean"], 'o', ms=2)
            axc[1].plot(df["channel"], df["noise"], '-')
            axc[0].set_ylabel("ADC")
            axc[1].set_ylabel("Noise")
            axc[1].set_xlabel("Channel")
            for ax in axc:
                ax.grid(axis="x")
            axc[0].set_title("Common mode subtraction")
            figc.savefig(subdir / "4_common_mode.png", dpi=150)

        if no_selections:
            return df

        # Chose a time window (one stdev)
        df = df[abs(df["time"] - delay) < sigma_t]
        if df.empty:
            print(f"Df {df_id} is empty after time cuts!")
            return None

        if df_id == PLOTCHANNEL:
            figc, axc = plt.subplots(2,1, gridspec_kw={'height_ratios': [3, 1]})
            axc[0].plot(df["channel"], df["adc_clean"], 'o', ms=2)
            axc[1].plot(df["channel"], df["noise"], '-')
            axc[0].set_ylabel("ADC")
            axc[1].set_ylabel("Noise")
            axc[1].set_xlabel("Channel")
            for ax in axc:
                ax.grid(axis="x")
            axc[0].set_title("Time cuts")
            figc.savefig(subdir / "5_time_cuts.png", dpi=150)

        # Region of interest
        ch_min = CHMIN
        ch_max = CHMAX
        channels_mask = (df["channel"] > ch_min) & (df["channel"] < ch_max)
        df = df[channels_mask]
        if df.empty:
            print(f"Df {df_id} is empty after channel selection!")
            return None

        if df_id == PLOTCHANNEL:
            figc, axc = plt.subplots(2,1, gridspec_kw={'height_ratios': [3, 1]})
            axc[0].plot(df["channel"], df["adc_clean"], 'o', ms=2)
            axc[1].plot(df["channel"], df["noise"], '-')
            axc[0].set_ylabel("ADC")
            axc[1].set_ylabel("Noise")
            axc[1].set_xlabel("Channel")
            for ax in axc:
                ax.grid(axis="x")
            axc[0].set_title("Channel cuts")
            figc.savefig(subdir / "6_channel_cuts.png", dpi=150)

        return df
    