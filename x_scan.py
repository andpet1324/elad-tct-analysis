"""
Example analysis: mean cleaned ADC against channel, over all runs.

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


class XScan(BaseAnalysis):
    DEFAULTS = {**BaseAnalysis.DEFAULTS, "update_config": False, "chfocus": 96}
    # plot() writes ch_to_x to the config, so a change of it must not count as a new setting here
    PLOT_KEYS = BaseAnalysis.PLOT_KEYS + ("ch_to_x","ch_to_x_corr","update_config","chfocus",)

    # Contains the data per position basically
    def plot(self) -> None:
        # The eta functions are kept here for overlay.py: "raw", "corrected" (angle) and the same with
        # "_offset" (eta = 0.5 offset correction) -> (eta in %, error, visible channels, xerr, channel positions)
        self.eta = {}
        # The shifted eta of every channel in one pitch, for overlay.py: "raw" or "corrected" -> table with the
        # columns ch, u (position in pitches), y (eta in %), var (variance of y) and xerr (in pitches)
        self.eta_pitch = {}
        # Define subdirs
        fitdir = isdir(self.plotdir / "fits")
        fitcorr = isdir(fitdir / "correction")
        hitsdir = isdir(self.plotdir / "hits")
        adcdir = isdir(self.plotdir / "adc")
        adccorr = isdir(adcdir / "corrected")
        etadir = isdir(self.plotdir / "eta")
        etacorr = isdir(etadir / "corrected")

        """" --------------- HITS PLOTS ---------------"""
        # GET HITS AND INIT ----------------------------
        d = self.get(CHANNEL_HITS)
        zs, volts = d["z"].unique(), d["voltage"].unique()
        # Rows are x, columns are channels, mean over files at the same x (e.g. several z)
        hits = d.astype({"x": float, "channel": float, "value": float}).pivot_table(
            index="x", columns="channel", values="value", aggfunc="mean")
        active = hits.columns[hits.sum() > 0.05 * hits.sum().max()]   # channels with real hits
        # z and voltage of the scan for the titles
        title = f"z = {', '.join(f'{v:.2f}' for v in sorted(zs))} mm, V = {', '.join(f'{v:g}' for v in sorted(volts))} V"
        residuals = None
        residuals_errors = None
        model_x = None   # channel positions of the unrotated sensor

        # HEATMAP CHANNEL VS X --------------------------
        fig, ax = plt.subplots(1, 1)
        mesh = ax.pcolormesh(hits.index, hits.columns, hits.T.to_numpy(), shading="nearest")
        fig.colorbar(mesh, label="Hits")
        ax.set_xlabel("Position in x [mm]")
        ax.set_ylabel("Channel")
        ax.set_ylim(active.min() - 3, active.max() + 3)   # skip the empty channels
        ax.xaxis.set_minor_locator(tck.AutoMinorLocator())
        ax.yaxis.set_minor_locator(tck.AutoMinorLocator())
        ax.tick_params(which="both", width=1, direction="out")   
        ax.set_title(self.tag_title(f"{self.cfg.hit_threshold} ADC hit threshold"), pad=12)
        ax.set_xlim(self.cfg.xmin, self.cfg.xmax)
        fig.savefig(hitsdir / "hits_map.png", dpi=150)
        plt.close(fig)

        # This reruns the channel to x mapping algorithm to be able to plot over the correction
        fits = {}   # per channel: (x, y, fitted curve, bin width), for the correction overlay
        for ch in active:
            s = hits[ch].sort_index()
            x = s.index.to_numpy(dtype=float)
            y = s.to_numpy(dtype=float)
            keep = spike_mask(x, y)
            x, y = x[keep], y[keep]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    warnings.simplefilter("error", OptimizeWarning)
                    # Counting error sqrt(N), at least 1 so empty positions do not get zero error
                    curve, popt, pcov, sigma, _ = fit_peak(
                        self.cfg.fit_model, x, y, np.sqrt(np.maximum(y, 1)), self.cfg.xerr,
                        self.cfg.pitch, base=y.min(), bounded=False)
                step = np.median(np.diff(x)) if len(x) > 1 else 1.0
                fits[ch] = (x, y, curve, step)
            except (RuntimeError, RuntimeWarning, OptimizeWarning, ValueError) as err:
                print(f"Fit failed with {err}")
                continue

        ch_to_x = self.ch_to_x
        ch_to_x_err = self.ch_to_x_err

        fig_ch, (ax_ch0, ax_ch1) = plt.subplots(2,1, sharex=True, height_ratios=[3,1])
        channels, x_mean = zip(*ch_to_x.items())
        _, x_mean_error = zip(*ch_to_x_err.items())
        sys_xerr = np.broadcast_to(np.asarray(self.cfg.xerr, dtype=float), 
                                np.shape(x_mean))
        stat_xerr = np.asarray(x_mean_error, dtype=float)
        total_err = np.sqrt(sys_xerr**2 + stat_xerr**2)
        ax_ch0.errorbar(channels, x_mean, yerr=total_err, fmt='o', ms=5, label="Gaussian mean")
        try:
            popt, pcov = np.polyfit(channels, x_mean, 1, 
                                    w=1/total_err, cov=True)
            xr = np.linspace(min(channels), max(channels), 100)
            ratio, ratio_err = popt[0] / self.cfg.pitch, np.sqrt(pcov[0,0]) / self.cfg.pitch
            # Signed tilt: arccos(slope/pitch) > 0 below the pitch, -arccos(pitch/slope) < 0 above it
            def signed_angle(r):
                return np.rad2deg(np.arccos(r) if r <= 1 else -np.arccos(1 / r))
            phi = signed_angle(ratio)
            # Half the angle change over +-1 sigma of the slope, the derivative diverges at ratio = 1
            phierr = (signed_angle(ratio - ratio_err) - signed_angle(ratio + ratio_err)) / 2
            true = np.polyval(popt, xr)
            formula = (f"arccos(slope/pitch) = arccos({popt[0]:.5f}/{self.cfg.pitch})" if ratio <= 1 else
                       f"-arccos(pitch/slope) = -arccos({self.cfg.pitch}/{popt[0]:.5f})")
            ax_ch0.plot(xr, true,
                       label=rf"$\phi$ = {formula} = {phi:.3f}$\pm${phierr:.5f} degrees")
            # Get the model for the non-rotated sensor
            model_intercept = np.polyval(popt, self.cfg.chfocus) - self.cfg.pitch * self.cfg.chfocus
            model = np.polyval([self.cfg.pitch, model_intercept], xr)
            model_x = {ch: self.cfg.pitch * ch + model_intercept for ch in ch_to_x}
            ax_ch0.plot(xr, model, color='black',
                       label=f"Ideal positions with no tilt")
            residuals = model - true   # mm
            xr_res = xr
            # model is independant on the intercept
            # error is only from slope
            residuals_errors = np.abs(self.cfg.chfocus - xr) * np.sqrt(pcov[0,0])
            ax_ch1.errorbar(xr, 1000 * residuals, yerr=1000 * residuals_errors, fmt="o", ms=5)
            for ch in ch_to_x.keys():
                ch_to_x[ch] = np.polyval(popt, ch)
        except Exception as err:
            print(f"fit failed with {err}!")

        ax_ch1.set_xlabel("Channel")
        ax_ch1.set_ylabel("Residual [µm]")
        ax_ch0.set_ylabel("Position in x [mm]")
        ax_ch0.set_title(title)
        ax_ch0.legend(fontsize="small", framealpha=0.8)
        fig_ch.savefig(fitdir / "ch_to_x.png", dpi=150)
        plt.close(fig_ch)

        # Plot the x spread after the length of the sensor
        if residuals is not None:
            fig_spr, ax_spr = plt.subplots(1,1)
            dxr = np.linspace(0, 1000 * self.cfg.depth, 100)
            phi_rad, phierr_rad = np.deg2rad(phi), np.deg2rad(phierr)
            spread = np.tan(phi_rad) * dxr
            # Error from the tilt only: d(tan phi) = sec^2(phi) dphi
            spread_err = dxr * phierr_rad / np.cos(phi_rad) ** 2
            ax_spr.plot(dxr, spread, color="C0",
                        label=rf"$\tan(\phi)\cdot d$")
            ax_spr.fill_between(dxr, spread - spread_err, spread + spread_err, color="C0", alpha=0.3, lw=0,
                                label=r"$\pm 1\sigma_\phi$")
            ax_spr.plot(dxr[-1], spread[-1], "o", color="C0", ms=5,
                        label=rf"$\Delta x$({1000 * self.cfg.depth:.0f} µm) = {spread[-1]:.2f}$\pm${spread_err[-1]:.2f} µm")
            ax_spr.legend(fontsize="small", framealpha=0.8)
            ax_spr.set_title(rf"$\phi$ = {phi:.3f}$\pm${phierr:.3f} degrees")
            ax_spr.set_xlabel("Depth [µm]")
            ax_spr.set_ylabel("Spread in x [µm]")
            fig_spr.savefig(fitdir / "tilt_spread.png", dpi=150)
            plt.close(fig_spr)

        # Save the mappings in the config, other scans can use them as cfg.ch_to_x and cfg.ch_to_x_corr
        if self.cfg.update_config:
            self.update_config(ch_to_x=ch_to_x, **({"ch_to_x_corr": model_x} if model_x else {}))

        # Overlay of the hits per channel before and after the angle correction. Same shift as
        # the ADC correction: each channel is moved by its residual w.r.t. the unrotated model.
        if residuals is not None:
            for ch, (x, y, curve, step) in fits.items():
                shift = float(np.interp(ch, xr_res, residuals))
                shift_err = float(np.interp(ch, xr_res, residuals_errors))
                xe_corr = np.hypot(self.cfg.xerr, shift_err)
                yerr = np.sqrt(np.maximum(y, 1))
                xf = np.linspace(x.min(), x.max(), 1000)
                fig, ax = plt.subplots(1, 1)
                for xs, c, lab, xe, cv in ((x, "C0", "Original", self.cfg.xerr, curve(xf)),
                                           (x + shift, "C2", "Corrected", xe_corr, curve(xf - shift))):
                    ax.stairs(y, np.append(xs - step / 2, xs[-1] + step / 2), color=c, label=lab)
                    ax.errorbar(xs, y, yerr=yerr, xerr=xe, fmt="none", ecolor=c, capsize=2)
                    ax.plot(xf + (shift if lab == "Corrected" else 0), cv, color=c, ls="--")
                ax.legend()
                ax.set_title(f"Ch {int(ch)}, {self.cfg.fit_model.replace('_', '-')} fit, "
                             f"{self.cfg.hit_threshold} ADC hit threshold")
                ax.set_xlabel("Position in x [mm]")
                ax.set_ylabel("Counts")
                fig.savefig(fitcorr / f"channel_{int(ch)}_{self.cfg.fit_model}_fit_corrected.png", dpi=150)
                plt.close(fig)

        fig, ax = plt.subplots(1, 1)
        for ch in active:
            ax.errorbar(hits.index, hits[ch], yerr=np.sqrt(np.maximum(hits[ch], 1)), xerr=self.cfg.xerr,
                        fmt="-o", ms=2, label=f"Ch {int(ch)}")
        ax.set_xlabel("Position in x [mm]")
        ax.set_ylabel("Hits")
        ax.set_xlim(self.cfg.xmin, self.cfg.xmax)

        ax_top = ax.twiny()
        ax_top.set_title(self.tag_title(f"{self.cfg.hit_threshold} ADC hit threshold"))
        ax_top.set_xlim(ax.get_xlim())
        visible = [(ch, x) for ch, x in ch_to_x.items() if self.cfg.xmin <= x <= self.cfg.xmax]
        ax_top.set_xticks([x for _, x in visible])
        ax_top.set_xticklabels([str(int(ch)) for ch, _ in visible])
        ax_top.tick_params(axis="x", labelrotation=90, labelsize="x-small")
        ax_top.set_xlabel("Channel")

        fig.savefig(hitsdir / "hits_vs_x.png", dpi=150)
        plt.close(fig)

        """" --------------- ADC PLOTS ---------------"""

        d = self.get(ADC_CLEAN)
        # Average over the runs for each channel
        d = d.astype({"x": float, "channel": float, "value": float, "error": float, "z": float, "voltage": float})

        adc_x = d.pivot_table(index="x", columns="channel", values="value", aggfunc="mean")
        err_x = d.pivot_table(index="x", columns="channel", values="error", aggfunc="mean")
        err_x = err_x.reindex(index=adc_x.index, columns=adc_x.columns)

        # Plot the total charge vs x
        adc_sum_x = d.groupby("x")["value"].sum()
        d = d.assign(err2=d["error"] ** 2)
        err_sum_x = np.sqrt(d.groupby("x")["err2"].sum())

        fig, ax = plt.subplots(1, 1)
        ax.errorbar(adc_sum_x.index, adc_sum_x.values, yerr=err_sum_x.values, xerr=self.cfg.xerr, fmt="o-", capsize=3)
        ax.set_xlim(self.cfg.xmin, self.cfg.xmax)
        ax.set_xlabel("Position in x [mm]")
        ax.set_ylabel("Total ADC")
        ax.xaxis.set_minor_locator(tck.AutoMinorLocator())
        ax.yaxis.set_minor_locator(tck.AutoMinorLocator())
        ax.tick_params(which="both", width=1, direction="out")

        # Channel numbers on the top axis, at the channel positions
        ax_top = ax.twiny()
        ax_top.set_xlim(ax.get_xlim())
        sum_visible = [(ch, x) for ch, x in ch_to_x.items() if self.cfg.xmin <= x <= self.cfg.xmax]
        ax_top.set_xticks([x for _, x in sum_visible])
        ax_top.set_xticklabels([str(int(ch)) for ch, _ in sum_visible])
        ax_top.tick_params(axis="x", labelrotation=90, labelsize="x-small")
        ax_top.set_xlabel("Channel")
        ax_top.set_title(self.tag_title(title))
        fig.savefig(adcdir / "adc_sum.png", dpi=150)
        plt.close(fig)

        # Angle correction: shift each channel by its residual (mm) w.r.t. the unrotated model
        adc_corr = err_corr = xerr_corr = None
        if residuals is not None:
            ch_vals = adc_x.columns.to_numpy(dtype=float)
            x_vals = adc_x.index.to_numpy(dtype=float)
            res_ch = np.interp(ch_vals, xr, residuals)
            res_err_ch = np.interp(ch_vals, xr, residuals_errors)

            adc_corr = adc_x.copy()
            for j, ch in enumerate(adc_x.columns):
                # value at ideal grid point g is the measured value at g - shift
                adc_corr[ch] = np.interp(x_vals - res_ch[j], x_vals, adc_x[ch].to_numpy(),
                                         left=np.nan, right=np.nan)
            err_corr = err_x.copy()
            # x error per channel: step error and position (slope) uncertainty in quadrature
            xerr_corr = {ch: float(np.hypot(self.cfg.xerr, res_err_ch[j]))
                         for j, ch in enumerate(adc_x.columns)}

        def adc_plots(adc_x, err_x, outdir, xerr, visible):
            plot_adc(adc_x, err_x, active, visible, self.tag_title(title), outdir / "adc_vs_channel.png",
                     self.cfg.xmin, self.cfg.xmax, xerr=xerr, total=True)

            adc_clean, err_clean = clean_adc(adc_x, err_x, active)
            plot_adc(adc_clean, err_clean, active, visible, self.tag_title(title), outdir / "adc_vs_channel_clean.png",
                     self.cfg.xmin, self.cfg.xmax, xerr=xerr, total=True)

            charge, charge_err = adc_clean.abs(), err_clean.copy()

            # Normalizing
            err_clean = err_clean.abs() / adc_clean.abs().max()
            adc_clean = adc_clean.abs() / adc_clean.abs().max()
            plot_adc(adc_clean, err_clean, active, visible, self.tag_title(title), outdir / "adc_vs_channel_normalized.png",
                     self.cfg.xmin, self.cfg.xmax, xerr=xerr)

            # Heatmap
            fig, ax = plt.subplots(1, 1)
            mesh = ax.pcolormesh(adc_clean.index, adc_clean.columns, adc_clean.T.to_numpy(), cmap='viridis', shading="nearest")
            fig.colorbar(mesh, label="Normalized ADC")
            ax.set_xlabel("Position in x [mm]")
            ax.set_ylabel("Channel")
            ax.set_ylim(active.min() - 3, active.max() + 3)   # skip the empty channels
            ax.xaxis.set_minor_locator(tck.AutoMinorLocator())
            ax.yaxis.set_minor_locator(tck.AutoMinorLocator())
            ax.tick_params(which="both", width=1, direction="out")
            ax.set_title(self.tag_title(title), pad=12)
            ax.set_xlim(self.cfg.xmin, self.cfg.xmax)
            fig.savefig(outdir / "adc_map.png", dpi=150)
            plt.close(fig)

            return charge, charge_err

        # (outdir, xerr, channel positions, ...): measured positions for the raw data,
        # model positions for the corrected data, whose peaks sit there
        sets = [(etadir, self.cfg.xerr, ch_to_x, *adc_plots(adc_x, err_x, adcdir, self.cfg.xerr, visible))]
        if adc_corr is not None:
            vis_corr = [(ch, x) for ch, x in model_x.items() if self.cfg.xmin <= x <= self.cfg.xmax]
            sets.append((etacorr, xerr_corr, model_x,
                         *adc_plots(adc_corr, err_corr, adccorr, xerr_corr, vis_corr)))
        else:
            print("No angle correction available (ch_to_x fit failed)")

        # Eta-function, for the uncorrected and the corrected data
        title0 = title
        for outdir, xerr, pos, charge, charge_err in sets:
            vis = [(ch, x) for ch, x in pos.items() if self.cfg.xmin <= x <= self.cfg.xmax]
            frac = {}
            err_frac = {}
            fig_eta, ax_eta = plt.subplots(1,1)
            fig_contr, ax_contr = plt.subplots(1,1)
            fig_pitch, ax_pitch = plt.subplots(1,1)
            fig_p50, ax_p50 = plt.subplots(1,1)
            fig_shift, ax_shift = plt.subplots(1,1)
            fig_norm, ax_norm = plt.subplots(1,1)
            fig_res, ax_res = plt.subplots(1,1)
            fig_extr, ax_extr = plt.subplots(1,1)
            cmap = plt.get_cmap("turbo", len(active))   # discrete: one colour per channel
            colors = {}
            contr_r, contr_l, contr_t = [], [], []   # points of all channels, averaged after the loop
            shifted = []   # the shifted eta of each channel, for overlay.py
            for i, ch in enumerate(active):
                colors[ch] = cmap(i)
                # The channel and the neighbour on each side
                q = charge.reindex(columns=[ch - 1, ch, ch + 1])
                e = charge_err.reindex(columns=[ch - 1, ch, ch + 1])
                xe = xerr[ch] if isinstance(xerr, dict) else xerr

                # Plot total charge contribution
                total = q.sum(axis=1, min_count=3)
                f = q[ch] / total
                near = (f.index.to_series() - pos[ch]).abs() < 1.5*self.cfg.pitch
                f = f.where(near.to_numpy())
                # Error on f = Q_c / (Q_l + Q_c + Q_r), uncorrelated per-channel errors
                s_c2 = e[ch] ** 2
                s_side2 = e[ch - 1] ** 2 + e[ch + 1] ** 2
                var = ((1 - f) ** 2 * s_c2 + f ** 2 * s_side2) / total ** 2

                ax_eta.errorbar(f.index, 100 * f, yerr=100 * np.sqrt(var), xerr=xe,
                                color=colors[ch])

                # Plot total only in one pitch
                xpitch = (f.index - pos[ch]) / self.cfg.pitch
                pitch_mask = (xpitch >= 0) & (xpitch <= 1)
                xpitch = xpitch[pitch_mask]
                fpitch = f[pitch_mask]
                varpitch = var[pitch_mask]

                # Now plot contribution from right channel
                tot_r = q[[ch, ch+1]].sum(axis=1, min_count=2)
                fr = q[ch] / tot_r
                s_c2 = e[ch] ** 2
                s_side2 = e[ch + 1] ** 2
                var = ((1 - fr) ** 2 * s_c2 + fr ** 2 * s_side2) / tot_r ** 2
                var_r = var
                fpitch_r = fr[pitch_mask]
                varpitch_r = var[pitch_mask]
                contr_r.append(pd.DataFrame({"u": xpitch, "y": 100*fpitch_r.to_numpy()}))

                # And left
                tot_l = q[[ch, ch+1]].sum(axis=1, min_count=2)
                fl = q[ch+1] / tot_l
                s_c2 = e[ch + 1] ** 2   # the channel in the numerator is ch+1 here
                s_side2 = e[ch] ** 2
                var = ((1 - fl) ** 2 * s_c2 + fl ** 2 * s_side2) / tot_l ** 2
                fpitch_l = fl[pitch_mask]
                varpitch_l = var[pitch_mask]
                contr_l.append(pd.DataFrame({"u": xpitch, "y": 100*fpitch_l.to_numpy()}))

                fpitch = fpitch# + fpitch_l
                contr_t.append(pd.DataFrame({"u": xpitch, "y": 100*fpitch.to_numpy()}))

                # THIS IS THE ONLY FRACTION WE WANT TO LOOK AT!
                fpitch = fpitch_r
                varpitch = varpitch_r

                ax_pitch.errorbar(xpitch, 100*fpitch, yerr=100*np.sqrt(varpitch), xerr=xe / self.cfg.pitch, 
                                  color=colors[ch])

                # Find where the slope intersects with 50%
                # Select and fit a few values close to 50%
                if fpitch.empty:
                    continue

                near = (fpitch - 0.5).abs() < (fpitch.max() - fpitch.min()) / 4
                # ax_pitch.errorbar(xpitch[near], 100*fpitch[near], yerr=100*np.sqrt(varpitch[near]), xerr=xe / self.cfg.pitch, fmt="-o", ms=5)
                if near.sum() < 3:
                    print(f"Ch {ch}: only {near.sum()} points near 50 %, skipping the fit")
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", RuntimeWarning)
                        warnings.simplefilter("error", OptimizeWarning)
                    popt, pcov = np.polyfit(xpitch[near], 100*fpitch[near], 1, 
                            w=1/(100*np.sqrt(varpitch[near])), cov=True)
                except (RuntimeError, RuntimeWarning, OptimizeWarning, ValueError) as err:
                    print(f"Fit failed with {err}")
                    continue
                xrange = np.linspace(xpitch[near].min()-0.1, xpitch[near].max()+0.1, 100)
                ax_pitch.plot(xrange, np.polyval(popt, xrange), "-", color="k")
                m, b = popt
                p50 = (50 - b) / m
                d = np.array([-p50 / m, -1 / m])
                p50_err = np.sqrt(d @ pcov @ d)
                diff = p50-0.5
                ax_p50.errorbar(ch, diff, yerr=p50_err, color=colors[ch])

                # Move the distribution to be centered
                # Redo the mask because previously masked data
                # might be relevant after the shift
                xshift = ((f.index - pos[ch]) / self.cfg.pitch) - diff
                shift_mask = (xshift >= 0) & (xshift <= 1)
                xshift = xshift[shift_mask]
                fpitch = fr[shift_mask]
                varpitch = var[shift_mask]
                ax_shift.errorbar(xshift, 100 * fpitch, yerr=100 * np.sqrt(varpitch),
                                xerr=xe / self.cfg.pitch, color=colors[ch])
                shifted.append(pd.DataFrame({"ch": ch, "u": xshift, "y": 100 * fpitch.to_numpy(),
                                             "var": 1e4 * var_r[shift_mask].to_numpy(), "xerr": xe / self.cfg.pitch}))

                # Now we look at asymmetries in x and y
                # Plot difference from ideal line.
                # First we normalize
                low, high = fpitch.min(), fpitch.max()
                fnorm = (fpitch - low) / (high - low)
                fnorm_err = np.sqrt(varpitch) / (high - low)
                ax_norm.errorbar(xshift, 100*fnorm, yerr=100*fnorm_err,
                                xerr=xe / self.cfg.pitch, color=colors[ch])

                # Now take the residual from optimum
                ideal = 100 * (1 - xshift)
                residual = 100 * fpitch - ideal
                ax_res.errorbar(xshift, residual, yerr=100 * np.sqrt(varpitch), 
                                xerr=xe / self.cfg.pitch, color=colors[ch])

                # Select left and right of p/2
                # and get the extremi
                left = xshift < 0.5
                right = xshift >= 0.5
                res_left = residual[left]
                il = np.nanargmax(res_left.to_numpy())
                left_extremum = res_left.iloc[il]
                left_x = xshift[left][il]
                left_err = np.sqrt(varpitch[left]).iloc[il]
                res_right = residual[right]
                ir = np.nanargmin(res_right.to_numpy())
                right_extremum = res_right.iloc[ir]
                right_x = xshift[right][ir]
                right_err = np.sqrt(varpitch[right]).iloc[ir]
                ax_extr.errorbar(left_x, left_extremum, yerr=100 * left_err, 
                                xerr=xe / self.cfg.pitch, color=colors[ch])
                ax_extr.errorbar(right_x, right_extremum, yerr=100 * right_err, 
                                xerr=xe / self.cfg.pitch, color=colors[ch])


            frac = pd.DataFrame(frac)
            err_frac = pd.DataFrame(err_frac)
            self.eta["corrected" if outdir == adccorr else "raw"] = (100 * frac, 100 * err_frac, vis, xerr, pos)
            if shifted:
                self.eta_pitch["corrected" if outdir == adccorr else "raw"] = pd.concat(shifted)
            title = title0 + rf", $\eta$ neighbours = $\pm${self.cfg.eta_neighbours}"
            ax_eta.legend(fontsize="small", framealpha=0.8)
            ax_top = ax_eta.twiny()
            ax_top.set_title(title)   # on the top axis, so it sits above the channel labels whatever their size
            ax_top.set_xlim(ax_eta.get_xlim())
            ax_top.set_xticks([x for _, x in visible])
            ax_top.set_xticklabels([str(int(ch)) for ch, _ in visible])
            ax_top.tick_params(axis="x", labelrotation=90, labelsize="x-small")
            ax_top.set_xlabel("Channel")
            ax_eta.set_xlabel("Position in x [mm]")
            ax_eta.set_ylabel("Charge fraction [%]")
            fig_eta.savefig(outdir / "eta_function.png", dpi=150)

            # Mean over the channels, in bins of the position in the pitch (20 bins from 0 to 1)
            d_r = pd.concat(contr_r).dropna()
            d_r["bin"] = pd.cut(d_r["u"], np.linspace(0, 1, 21), labels=False, include_lowest=True)
            g_r = d_r.groupby("bin")
            ax_contr.errorbar(g_r["u"].mean(), g_r["y"].mean(), yerr=g_r["y"].std() / np.sqrt(g_r["y"].count()),
                              fmt="--o", label="Left channel")

            d_l = pd.concat(contr_l).dropna()
            d_l["bin"] = pd.cut(d_l["u"], np.linspace(0, 1, 21), labels=False, include_lowest=True)
            g_l = d_l.groupby("bin")
            ax_contr.errorbar(g_l["u"].mean(), g_l["y"].mean(), yerr=g_l["y"].std() / np.sqrt(g_l["y"].count()),
                              fmt="-.x", label="Right channel")

            ax_contr.legend(fontsize="small", framealpha=0.8)

            ax_contr.set_xlabel("Pitch")
            ax_contr.set_ylabel("Charge fraction [%]")
            ax_contr.set_title(title)
            fig_contr.savefig(outdir / "eta_pitch_contributions.png", dpi=150)

            ax_pitch.set_xlabel("Pitch")
            ax_pitch.set_ylabel("Charge fraction [%]")
            ax_pitch.set_title(title)
            fig_pitch.savefig(outdir / "eta_pitch.png", dpi=150)

            ax_p50.set_xlabel("Channel")
            ax_p50.set_ylabel("Distance from p/2 at Q = 50%")
            ax_p50.set_title(title)
            fig_p50.savefig(outdir / "p50.png", dpi=150)

            ax_shift.set_xlabel("Pitch")
            ax_shift.set_ylabel("Charge fraction [%]")
            ax_shift.set_title(title)
            fig_shift.savefig(outdir / "eta_pitch_shifted.png", dpi=150)

            ax_norm.set_xlabel("Pitch")
            ax_norm.set_ylabel("Charge fraction [%]")
            ax_norm.set_title(title)
            ax_norm.plot([0, 1], [100, 0], "k--", lw=1, label="Theoretical optimum")
            ax_norm.legend(fontsize="small", framealpha=0.8)
            fig_norm.savefig(outdir / "eta_norm.png", dpi=150)

            ax_res.set_xlabel("Pitch")
            ax_res.set_ylabel("Residual")
            ax_res.set_title(title)
            ax_res.axhline(0, color="k", ls="--", lw=1)
            fig_res.savefig(outdir / "eta_residual.png", dpi=150)

            ax_extr.set_xlabel("Pitch")
            ax_extr.set_ylabel("Residual")
            ax_extr.set_title(title)
            ax_extr.axhline(0, color="k", ls="--", lw=1)
            fig_extr.savefig(outdir / "eta_residual_extremum.png", dpi=150)



if __name__ == "__main__":
    XScan().run()
