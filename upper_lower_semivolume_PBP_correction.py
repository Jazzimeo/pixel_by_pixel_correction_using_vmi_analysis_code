# -*- coding: utf-8 -*-
"""
Created on Thu Feb 26 11:47:47 2026

---------------
XUV + IR + Rotation
---------------

@author: mjaha_ivl94ol
"""

#%% 0) Imports
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.image import NonUniformImage
import scipy.ndimage as ndi
import glob
import cmasher as cmr

import vmi_analysis_library as vmi
import utility_library as util


#%% 1) Paths and settings
# --- data paths ---
datapath_delay = 'D:/2SB_800_800_stabilization/2026-04-01/Delay_scan/*'  #'D:/2026-04-01_2SB_800_800_stabilization/Delay_scan/*'   #'D:/2SB_RABBITT_beamtime/He10/*'
datapath_CEP   = 'D:/2SB_800_800_stabilization/2026-04-01/CEP_scan/*' #'D:/2026-04-01_2SB_800_800_stabilization/CEP_scan/*'   #'D:/2SB_RABBITT_beamtime/New_CEP/*' #New_CEP/*'   #the_CEP/*'
#energy_scale_file = 'D:/2SB_RABBITT_beamtime/energy_scale_beamtime_day_1_10µJ_Ar_new_origin_971_611.h5'
energy_scale_file = 'D:/2SB_RABBITT_beamtime/energy_scale_beamtime_day_2_10µJ_He_new_origin_971_611.h5'
#energy_scale_file = 'D:/2SB_RABBITT_beamtime/energy_scale_beamtime_day_2_10µJ_He_new_origin_976_612.h5'
# --- gas labels (set these correctly for your actual scans) ---
GAS_DELAY = 'He' 
GAS_CEP   = 'He'

# --- common origin (IMPORTANT: same one everywhere) ---
origin = (969, 612)   # (row, col)

# --- correction-map settings ---
CORRECT_HALF = "bottom"    # "bottom" if lower half is weaker, "top" if upper half is weaker
MIN_COUNTS = 3  #3
SMOOTH_SIGMA = 3
CLIP_RANGE = (0.8, 1.6) #(0.8, 1.6)
EXCLUDE_CENTER_PIXEL = True

print("Origin:", origin)
print("Correction half:", CORRECT_HALF)
print("MIN_COUNTS:", MIN_COUNTS, "SMOOTH_SIGMA:", SMOOTH_SIGMA, "CLIP_RANGE:", CLIP_RANGE)


#%% 2) Load raw delay and CEP scans (UNCORRECTED)
datafiles_delay = glob.glob(datapath_delay)
datafiles_CEP   = glob.glob(datapath_CEP)

delay_scan = vmi.VMI_scan(GAS_DELAY, 'delay scan')
delay_scan.read_scan_files(datafiles_delay)
delay_scan.origin = origin

CEP_scan = vmi.VMI_scan(GAS_CEP, 'CEP scan')
CEP_scan.read_scan_files(datafiles_CEP)
CEP_scan.origin = origin

print("delay_scan.scan shape:", delay_scan.scan.shape)
print("CEP_scan.scan shape  :", CEP_scan.scan.shape)

# Keep raw copies so we can compare before/after later
delay_raw_before = delay_scan.scan.copy()
CEP_raw_before   = CEP_scan.scan.copy()

#%% Apply chosen rotation to BOTH raw scans before correction map and Abel inversion

####------------------------------------------- Angle selection ---------------------------


BEST_ANGLE = 2.0   # <-- replace with best angle from the test above

for i in range(delay_raw_before.shape[0]):
    delay_raw_before[i] = ndi.rotate(delay_raw_before[i], BEST_ANGLE, reshape=False, order=1, mode='nearest')

for i in range(CEP_raw_before.shape[0]):
    CEP_raw_before[i] = ndi.rotate(CEP_raw_before[i], BEST_ANGLE, reshape=False, order=1, mode='nearest')

# Now overwrite the scan stacks
delay_scan.scan = delay_raw_before.copy()
CEP_scan.scan   = CEP_raw_before.copy()

#%% 3) Build ONE static correction map from DELAY-SCAN average raw image
# This is the safe XUV+IR approach:
# average over all delay steps -> oscillation averages out -> static gain map

avg_raw_delay = np.mean(delay_raw_before, axis=0)

print("avg_raw_delay shape:", avg_raw_delay.shape)
print("avg_raw_delay min/max:", np.min(avg_raw_delay), np.max(avg_raw_delay))
print("avg_raw_delay mean/std:", np.mean(avg_raw_delay), np.std(avg_raw_delay))

# Plot average raw delay image
plt.figure(figsize=(8, 5))
plt.imshow(avg_raw_delay.T, origin='lower', aspect='auto')
plt.axhline(origin[1], color='w', ls='--', lw=1, label=f"split @ {origin[1]}")
plt.title("Average RAW delay scan (before correction)")
plt.xlabel("axis 0")
plt.ylabel("axis 1")
plt.legend()
plt.colorbar(label="counts")
plt.tight_layout()
plt.show()

# Integrated profile around split
profile_before = np.sum(avg_raw_delay, axis=0)
plt.figure(figsize=(9, 4))
plt.plot(profile_before, lw=1.2)
plt.axvline(origin[1], color='r', ls='--', lw=1, label=f"split @ {origin[1]}")
plt.title("Integrated profiles around split (delay avg BEFORE)")
plt.xlabel("axis 1 index")
plt.ylabel("Integrated counts (sum over axis 0)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


#%% 4) Inline correction-map calculation (from delay average)
c = int(origin[1])               # split index along axis=1
ny = avg_raw_delay.shape[1]
eps = 1e-12

if EXCLUDE_CENTER_PIXEL:
    m = min(c, ny - (c + 1))
    # same orientation you used before:
    bot_slice = slice(c - m, c)           # left side of split
    top_slice = slice(c + 1, c + 1 + m)   # right side of split
else:
    m = min(c, ny - c - 1)
    top_slice = slice(c - m, c + 1)
    bot_slice = slice(c, c + m + 1)

print("split index c =", c)
print("paired half-width m =", m)
print("bot_slice =", bot_slice)
print("top_slice =", top_slice)

top = avg_raw_delay[:, top_slice].astype(float)
bot = avg_raw_delay[:, bot_slice].astype(float)

# mirror paired pixels
bot_mirrored_to_top = bot[:, ::-1]
top_mirrored_to_bot = top[:, ::-1]

corr_map = np.ones_like(avg_raw_delay, dtype=float)

if CORRECT_HALF.lower() == "top":
    # scale TOP to match BOTTOM
    ratio_raw = np.ones_like(top, dtype=float)
    valid = (top > MIN_COUNTS) & (bot_mirrored_to_top > MIN_COUNTS)
    ratio_raw[valid] = bot_mirrored_to_top[valid] / (top[valid] + eps)

    ratio_smooth = ratio_raw.copy()
    ratio_smooth[~valid] = 1.0
    ratio_smooth = ndi.gaussian_filter(ratio_smooth, sigma=SMOOTH_SIGMA)
    ratio_smooth[~valid] = 1.0
    ratio_smooth = np.clip(ratio_smooth, CLIP_RANGE[0], CLIP_RANGE[1])

    corr_map[:, top_slice] = ratio_smooth

elif CORRECT_HALF.lower() == "bottom":
    # scale BOTTOM to match TOP
    ratio_raw = np.ones_like(bot, dtype=float)
    valid = (bot > MIN_COUNTS) & (top_mirrored_to_bot > MIN_COUNTS)
    ratio_raw[valid] = top_mirrored_to_bot[valid] / (bot[valid] + eps)

    ratio_smooth = ratio_raw.copy()
    #ratio_smooth[~valid] = 1.0
    #ratio_smooth = ndi.gaussian_filter(ratio_smooth, sigma=SMOOTH_SIGMA)
    #ratio_smooth[~valid] = 1.0
    ratio_smooth = ratio_smooth #np.clip(ratio_smooth, CLIP_RANGE[0], CLIP_RANGE[1])

    corr_map[:, bot_slice] = ratio_smooth

else:
    raise ValueError("CORRECT_HALF must be 'top' or 'bottom'")

print("valid pixels:", int(np.sum(valid)), "/", valid.size, f"({100*np.sum(valid)/valid.size:.2f}%)")
print("ratio_raw min/max/mean:", np.min(ratio_raw), np.max(ratio_raw), np.mean(ratio_raw))
print("ratio_smooth min/max/mean:", np.min(ratio_smooth), np.max(ratio_smooth), np.mean(ratio_smooth))
print("corr_map min/max/mean:", np.min(corr_map), np.max(corr_map), np.mean(corr_map))

# Diagnostics for corr_map
fig, axs = plt.subplots(2, 3, figsize=(14, 8))

axs[0, 0].set_title("Delay avg raw")
axs[0, 0].imshow(avg_raw_delay.T, origin='lower', aspect='auto')
axs[0, 0].axhline(origin[1], color='w', ls='--', lw=0.8)

axs[0, 1].set_title("Correction map (full)")
im1 = axs[0, 1].imshow(corr_map.T, origin='lower', aspect='auto',
                       cmap='seismic', vmin=0.8, vmax=1.2)
axs[0, 1].axhline(origin[1], color='k', ls='--', lw=0.8)
plt.colorbar(im1, ax=axs[0, 1], fraction=0.046, pad=0.04)

axs[0, 2].set_title("Valid mask")
axs[0, 2].imshow(valid.T, origin='lower', aspect='auto', cmap='gray')

axs[1, 0].set_title("ratio_raw")
im2 = axs[1, 0].imshow(ratio_raw.T, origin='lower', aspect='auto',
                       cmap='seismic', vmin=CLIP_RANGE[0], vmax=CLIP_RANGE[1])
plt.colorbar(im2, ax=axs[1, 0], fraction=0.046, pad=0.04)

axs[1, 1].set_title("ratio_smooth")
im3 = axs[1, 1].imshow(ratio_smooth.T, origin='lower', aspect='auto',
                       cmap='seismic', vmin=CLIP_RANGE[0], vmax=CLIP_RANGE[1])
plt.colorbar(im3, ax=axs[1, 1], fraction=0.046, pad=0.04)

axs[1, 2].set_title("Histogram of correction factors")
axs[1, 2].hist(ratio_smooth[np.isfinite(ratio_smooth)].ravel(), bins=100)
axs[1, 2].axvline(1.0, color='r', ls='--', lw=1)
axs[1, 2].set_xlabel("factor")

plt.tight_layout()
plt.show()


#%% 5) Apply THE SAME corr_map to BOTH raw scans (delay + CEP), before Abel inversion
delay_raw_after = delay_raw_before * corr_map[None, :, :]
CEP_raw_after   = CEP_raw_before   * corr_map[None, :, :]

# Replace scan data with corrected versions
delay_scan.scan = delay_raw_after
CEP_scan.scan   = CEP_raw_after

# Quick before/after average plots
avg_delay_after = np.mean(delay_scan.scan, axis=0)
avg_CEP_before  = np.mean(CEP_raw_before, axis=0)
avg_CEP_after   = np.mean(CEP_scan.scan, axis=0)

fig, axs = plt.subplots(2, 2, figsize=(11, 8))

axs[0, 0].set_title("Delay avg BEFORE")
axs[0, 0].imshow(avg_raw_delay.T, origin='lower', aspect='auto')
axs[0, 0].axhline(origin[1], color='w', ls='--', lw=0.8)

axs[0, 1].set_title("Delay avg AFTER")
axs[0, 1].imshow(avg_delay_after.T, origin='lower', aspect='auto')
axs[0, 1].axhline(origin[1], color='w', ls='--', lw=0.8)

axs[1, 0].set_title("CEP avg BEFORE")
axs[1, 0].imshow(avg_CEP_before.T, origin='lower', aspect='auto')
axs[1, 0].axhline(origin[1], color='w', ls='--', lw=0.8)

axs[1, 1].set_title("CEP avg AFTER")
axs[1, 1].imshow(avg_CEP_after.T, origin='lower', aspect='auto')
axs[1, 1].axhline(origin[1], color='w', ls='--', lw=0.8)

plt.tight_layout()
plt.show()

# Integrated profiles around split (delay) before/after
profile_after = np.sum(avg_delay_after, axis=0)

plt.figure(figsize=(9, 4))
plt.plot(profile_before, label='Delay before')
plt.plot(profile_after, label='Delay after')
plt.axvline(origin[1], color='r', ls='--', lw=1, label=f"split @ {origin[1]}")
plt.title("Integrated profiles around split (delay: before vs after)")
plt.xlabel("axis 1 index")
plt.ylabel("Integrated counts")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


#%% 6) Build uncorrected and corrected VMI objects (so you can compare BEFORE vs AFTER)
# --- uncorrected copies ---
delay_unc = vmi.VMI_scan(GAS_DELAY, 'delay uncorrected')
delay_unc.scan = delay_raw_before.copy()
delay_unc.nsteps = delay_raw_before.shape[0]
delay_unc.origin = origin

CEP_unc = vmi.VMI_scan(GAS_CEP, 'CEP uncorrected')
CEP_unc.scan = CEP_raw_before.copy()
CEP_unc.nsteps = CEP_raw_before.shape[0]
CEP_unc.origin = origin

# --- corrected copies ---
delay_cor = vmi.VMI_scan(GAS_DELAY, 'delay corrected')
delay_cor.scan = delay_raw_after.copy()
delay_cor.nsteps = delay_raw_after.shape[0]

delay_cor.origin = origin

CEP_cor = vmi.VMI_scan(GAS_CEP, 'CEP corrected')
CEP_cor.scan = CEP_raw_after.copy()
CEP_cor.nsteps = CEP_raw_after.shape[0]
CEP_cor.origin = origin


#%% 7) Abel inversion, energy scale, phase scale (apply same pipeline to all 4)
all_scans = [delay_unc, delay_cor, CEP_unc, CEP_cor]

for s in all_scans:
    print("Processing:", s.name)
    s.perform_abel_inversion(origin=origin, theta=(0, np.pi))
    s.read_energy_scale(energy_scale_file)

# phase axes
delay_unc.phase_scale(150, 'mrad')
delay_cor.phase_scale(150, 'mrad')

CEP_unc.phase_scale(0.04, 'mm')
CEP_cor.phase_scale(0.04, 'mm')


#%% 8) Build upper/lower RABBITT objects and prepare analysis
# --- delay ---
delay_unc_up   = vmi.RABBITT_scan(delay_unc)
delay_unc_down = vmi.RABBITT_scan(delay_unc, theta_range=[-np.pi, 0])

delay_cor_up   = vmi.RABBITT_scan(delay_cor)
delay_cor_down = vmi.RABBITT_scan(delay_cor, theta_range=[-np.pi, 0])

# --- CEP ---
CEP_unc_up     = vmi.RABBITT_scan(CEP_unc)
CEP_unc_down   = vmi.RABBITT_scan(CEP_unc, theta_range=[-np.pi, 0])

CEP_cor_up     = vmi.RABBITT_scan(CEP_cor)
CEP_cor_down   = vmi.RABBITT_scan(CEP_cor, theta_range=[-np.pi, 0])

all_rabbitts = [
    delay_unc_up, delay_unc_down, delay_cor_up, delay_cor_down,
    CEP_unc_up, CEP_unc_down, CEP_cor_up, CEP_cor_down
]

for r in all_rabbitts:
    r.prepare_analysis(integral_width=1, smoothE=5, smoothT=3) # old# integral_width=2, smoothE=3, smoothT=1)


#%% 9) Plot function (same style as yours, with safe .copy())

import matplotlib as mpl

# ---------- LaTeX and font settings (RSI / RevTeX4-2 style) ----------
mpl.rcParams.update({
    "text.usetex": True,                   # Use LaTeX text rendering
    "font.family": "serif",                # Serif font (Times)
    "font.serif": ["Times"],               # Matches AIP/RSI font
    "axes.labelsize": 16,                  # Axis label font size
    "font.size": 14,                       # General text size (RSI reprint)
    "legend.fontsize": 16,                  # Legend text
    "xtick.labelsize": 13,                  # Tick labels
    "ytick.labelsize": 13,
    "figure.dpi": 300,                     # High-quality output
    "axes.linewidth": 0.9                  # Thin axis lines
})

######################################################## saving for same font



def experimental_plot(first_data, second_data, n_traces=6, cmap='cmr.pride', title=None):

    image_data1 = first_data.data_smooth.copy()
    image_data2 = second_data.data_smooth.copy()
    oscillation_data1 = first_data.SB_oscillation.copy()
    oscillation_data2 = second_data.SB_oscillation.copy()
    sideband_numbers = first_data.n_sidebands.copy()
    y_axis = first_data.energies.copy()

    if first_data.scan_type is first_data.types.DELAY:
        x_axis = first_data.times
        x_axis_label = r"Delay (fs)"
    elif first_data.scan_type is first_data.types.CEP:
        x_axis = first_data.angles
        x_axis_label = r"CEP Phase $\varphi_{\mathrm{CEP}}$ (rad)"
    else:
        raise ValueError("Run phase_scale first.")

    xlim = (x_axis[0], x_axis[-1])
    ylim = (1.25, 15)
    
    #old
    # n_traces = int(np.min((n_traces, 11)))
    # oscillation_data1 = oscillation_data1[:n_traces]
    # oscillation_data2 = oscillation_data2[:n_traces]
    # sideband_numbers  = sideband_numbers[:n_traces]
    #new
     
    
    start = 1                  # skip first sideband
    stop  = start + n_traces   # then take n_traces sidebands
    oscillation_data1 = oscillation_data1[start:stop]
    oscillation_data2 = oscillation_data2[start:stop]
    sideband_numbers  = sideband_numbers[start:stop]

    

    normalization_factor = np.max(np.stack((image_data1, image_data2)))
    image_data1 /= normalization_factor
    image_data2 /= normalization_factor
    oscillation_data1 /= normalization_factor
    oscillation_data2 /= normalization_factor

    oscillation_sum = oscillation_data1 + oscillation_data2
    oscillation_sum -= np.mean(oscillation_sum, axis=1, keepdims=True)

    below_harmonic = np.floor((sideband_numbers - 1) / 2) * 2 + 1
    above_harmonic = np.ceil((sideband_numbers - 1) / 2) * 2 + 1
    sign = ['+' if r > 1 else '-' for r in (sideband_numbers - below_harmonic)]

    fig = plt.figure(figsize=(10, 12))
    if title is not None:
        fig.suptitle(title, y=0.995, fontsize=13)

    height_ratios = [3, 0.6] + [1] * n_traces
    gs = GridSpec(
        1 + 1 + n_traces, 3,
        width_ratios=[1, 1, 0.05],
        height_ratios=height_ratios,
        hspace=0.00,
        wspace=0.05,
        figure=fig
    )

    ax_cm1 = fig.add_subplot(gs[0, 0])
    im1 = NonUniformImage(ax_cm1, interpolation='nearest', extent=(*xlim, *ylim), cmap=cmap)
    im1.set_data(x_axis, y_axis, image_data1.T)
    ax_cm1.add_image(im1)
    ax_cm1.set_xlim(xlim)
    ax_cm1.set_ylim(ylim)
    ax_cm1.text(0.03, 0.95, r"(a)", transform=ax_cm1.transAxes,
                ha="left", va="top", color="white")
    ax_cm1.set_xlabel(x_axis_label)
    ax_cm1.set_ylabel('Kinetic energy (eV)')
    im1.set_clim(0, 1)

    ax_cm2 = fig.add_subplot(gs[0, 1], sharey=ax_cm1)
    im2 = NonUniformImage(ax_cm2, interpolation='nearest', extent=(*xlim, *ylim), cmap=cmap)
    im2.set_data(x_axis, y_axis, image_data2.T)
    ax_cm2.add_image(im2)
    ax_cm2.set_xlim(xlim)
    ax_cm2.set_ylim(ylim)
    ax_cm2.text(0.03, 0.95, r"(b)", transform=ax_cm2.transAxes,
                ha="left", va="top", color="white")
    ax_cm2.set_xlabel(x_axis_label)
    im2.set_clim(0, 1)

    plt.setp(ax_cm2.get_yticklabels(), visible=False)
    cbar_ax = fig.add_subplot(gs[0, 2])
    fig.colorbar(im1, cax=cbar_ax)

    line_axes = []
    for i in range(n_traces):
        labelstr = '$\\mathrm{SB}_{' + str(int(below_harmonic[i])) + ',' + \
                   str(int(above_harmonic[i])) + '}^{(' + sign[i] + ')}$'
        ax = fig.add_subplot(gs[2 + i, :])
        ax.set_xlim(xlim)
        ax.plot(x_axis, oscillation_data1[i], '^-', c='b', ms=4, lw=0.5) #ms=4, lw=0.5
        ax.plot(x_axis, oscillation_data2[i], 'v-', c='r', ms=4, lw=0.5) #ms=4, lw=0.5
        ax.plot(x_axis, oscillation_sum[i], 'o', c='gray', ms=1.5, label=labelstr, lw=0.3) #'o-',ms=2, lw=0.3
        line_axes.append(ax)
        ax.legend(loc='upper left', handlelength=0.3, numpoints=1)
        
        # >>> ADD THIS: (c) ... (h) panel letters on the right <<<
        panel_letter = chr(ord('c') + i)   # c, d, e, f, g, h ...
        ax.text(
        0.985, 0.93, f"({panel_letter})",   # x,y in axes coords
        transform=ax.transAxes,
        ha='right', va='top',
        #fontsize=11,
        bbox=dict(boxstyle="round", facecolor='white', alpha=0.9, edgecolor='none', pad=0.3))

    for ax in line_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
    line_axes[-1].set_xlabel(x_axis_label)
######---------------------------------------------- for saving--------
    # plt.gcf().savefig(
    #     r"D:/2SB_RABBITT_beamtime/SB_plots/Delay_PBP_correction_6SB_fig10_12.pdf",
    #     format="pdf",
    #     bbox_inches="tight",
    #     dpi=300   # doesn't hurt (mostly for raster parts)
    # )
######---------------------------------------------- for saving--------
    fig.tight_layout()
    plt.show()


# 10) Plot BEFORE vs AFTER for delay and CEP
#experimental_plot(delay_unc_up, delay_unc_down, title="DELAY scan - BEFORE correction")
experimental_plot(delay_cor_up, delay_cor_down)#, title="DELAY scan - AFTER correction,(967,611),Angle=-2")

#experimental_plot(CEP_unc_up, CEP_unc_down, title="CEP scan - BEFORE correction")
experimental_plot(CEP_cor_up, CEP_cor_down)#, title="CEP scan - AFTER correction,(967,613), 2°")


#%% Save RABBITT figure data (heatmaps + SB oscillations) into one HDF5 file

#----------------------------- saving for Zenodo --------------------
"""
This block saves the data needed to reproduce your multi-panel RABBITT figure:
- heatmaps (upper and lower semi-volumes): data_smooth + axes
- sideband oscillations: SB_oscillation (upper/lower) + summed trace
- sideband labels (below/above harmonics and +/- sign)
- basic metadata

It does NOT save the full raw VMI images; only the processed arrays used in the plot.
Author: Jahanzeb
"""

import os
import numpy as np
import h5py
from datetime import datetime

def save_rabbitt_figure_h5(first_data, second_data, out_h5,
                           n_traces=6, start=1,
                           energy_ylim=(1.25, 15.0),
                           note=""):
    """
    first_data, second_data: your vmi.RABBITT_scan objects (e.g., delay_cor_up, delay_cor_down)
    Saves the arrays required to reproduce the plot produced by experimental_plot().
    """

    # ---------- pull arrays ----------
    image_data1 = first_data.data_smooth.copy()
    image_data2 = second_data.data_smooth.copy()

    osc1 = first_data.SB_oscillation.copy()
    osc2 = second_data.SB_oscillation.copy()

    sideband_numbers = first_data.n_sidebands.copy()
    energies = first_data.energies.copy()

    # ---------- x-axis depends on scan type ----------
    if first_data.scan_type is first_data.types.DELAY:
        x_axis = np.asarray(first_data.times, dtype=np.float64)
        x_label = "Delay"
        x_units = "fs"
        scan_type = "DELAY"
    elif first_data.scan_type is first_data.types.CEP:
        x_axis = np.asarray(first_data.angles, dtype=np.float64)
        x_label = "CEP phase"
        x_units = "rad"   # if your phase_scale set rad; adjust if mm/mrad
        scan_type = "CEP"
    else:
        raise ValueError("Unknown scan_type. Run phase_scale() first.")

    # ---------- select sidebands used in the plot ----------
    stop = start + n_traces
    osc1 = osc1[start:stop]
    osc2 = osc2[start:stop]
    sbn  = sideband_numbers[start:stop]

    # ---------- normalize like in your plotting ----------
    normalization_factor = np.max(np.stack((image_data1, image_data2)))
    image1n = image_data1 / normalization_factor
    image2n = image_data2 / normalization_factor
    osc1n   = osc1 / normalization_factor
    osc2n   = osc2 / normalization_factor

    osc_sum = osc1n + osc2n
    osc_sum = osc_sum - np.mean(osc_sum, axis=1, keepdims=True)

    # ---------- compute SB labels (below/above harmonics and +/-) ----------
    below_harmonic = np.floor((sbn - 1) / 2) * 2 + 1
    above_harmonic = np.ceil((sbn - 1) / 2) * 2 + 1
    sign = np.array(['+' if r > 1 else '-' for r in (sbn - below_harmonic)], dtype="S1")

    # ---------- save ----------
    with h5py.File(out_h5, "w") as h5:
        # global metadata
        h5.attrs["created_utc"] = datetime.utcnow().isoformat() + "Z"
        h5.attrs["scan_type"] = scan_type
        h5.attrs["description"] = "RABBITT figure data: heatmaps + sideband oscillations (upper/lower) used in the manuscript plot."
        h5.attrs["note"] = note
        h5.attrs["normalization"] = "all arrays divided by max(stack(image1,image2)); osc_sum mean removed per sideband"
        h5.attrs["energy_ylim_eV"] = energy_ylim
        h5.attrs["n_traces"] = int(n_traces)
        h5.attrs["start_sideband_index"] = int(start)

        # axes
        g_axes = h5.create_group("axes")
        g_axes.create_dataset("x_axis_fs", data=x_axis.astype(np.float64))
        g_axes.attrs["x_label"] = x_label
        g_axes.attrs["x_units"] = x_units
        g_axes.create_dataset("energy_eV", data=np.asarray(energies, dtype=np.float64))

        # heatmaps
        g_img = h5.create_group("heatmaps")
        g_img.create_dataset("upper_image_norm", data=image1n.astype(np.float32))  # shape: (Nx, Ne) or (Nsteps, Nenergy)
        g_img.create_dataset("lower_image_norm", data=image2n.astype(np.float32))
        g_img.attrs["what"] = "data_smooth normalized; intended for NonUniformImage with image.T"

        # oscillations
        g_osc = h5.create_group("oscillations")
        g_osc.create_dataset("upper_SB_osc_norm", data=osc1n.astype(np.float32))   # (n_traces, Nx)
        g_osc.create_dataset("lower_SB_osc_norm", data=osc2n.astype(np.float32))
        g_osc.create_dataset("sum_SB_osc_norm",   data=osc_sum.astype(np.float32))

        # sideband labeling
        g_sb = h5.create_group("sidebands")
        g_sb.create_dataset("sideband_numbers", data=np.asarray(sbn, dtype=np.float64))
        g_sb.create_dataset("below_harmonic", data=below_harmonic.astype(np.int64))
        g_sb.create_dataset("above_harmonic", data=above_harmonic.astype(np.int64))
        g_sb.create_dataset("sign_pm", data=sign)  # bytes '+'/'-'

        # provenance
        g_src = h5.create_group("provenance")
        g_src.attrs["first_object_name"] = getattr(first_data, "name", "first_data")
        g_src.attrs["second_object_name"] = getattr(second_data, "name", "second_data")

    print("Saved RABBITT figure data to:", out_h5)


# ----------------------------
# Example usage (adjust output path)
# ----------------------------
out_folder = r"D:\2SB_RABBITT_beamtime\zenodo_exports"
os.makedirs(out_folder, exist_ok=True)

# Save the "DELAY AFTER correction" figure data (the one you plot)
# out_h5_delay = os.path.join(out_folder, "RABBITT_delay_trace_figdata.h5")
# save_rabbitt_figure_h5(delay_cor_up, delay_cor_down, out_h5_delay,
#                        n_traces=6, start=1,
#                        energy_ylim=(1.25, 15.0),
#                        note="Delay scan AFTER correction; upper/lower semi-volumes; data used for multi-panel figure.")

# If you also want CEP AFTER correction (uncomment):
out_h5_cep = os.path.join(out_folder, "RABBITT_CEP_trace_figdata.h5")
save_rabbitt_figure_h5(CEP_cor_up, CEP_cor_down, out_h5_cep,
                       n_traces=6, start=1,
                       energy_ylim=(1.25, 15.0),
                       note="CEP scan AFTER correction; upper/lower semi-volumes; data used for multi-panel figure.")

#%%%-----------------   Double Check --------------------------

#%% Load + plot RABBITT figure data from HDF5 (reproduce the multi-panel figure)
"""
Reads the HDF5 file and reproduces:
- two heatmaps (upper/lower)
- n_traces line panels with upper/lower oscillations + sum

Author: Jahanzeb
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.image import NonUniformImage

def plot_rabbitt_from_h5(h5file, cmap="viridis"):
    with h5py.File(h5file, "r") as f:
        # axes
        x = f["axes/x_axis_fs"][()]                 # (Nx,)
        E = f["axes/energy_eV"][()]              # (Ne,)
        scan_type = f.attrs.get("scan_type", "UNKNOWN")

        # heatmaps (stored as (Nx,Ne)
        img_up = f["heatmaps/upper_image_norm"][()]   # (Nx,Ne)
        img_dn = f["heatmaps/lower_image_norm"][()]   # (Nx,Ne)

        # oscillations (n_traces, Nx)
        osc_up = f["oscillations/upper_SB_osc_norm"][()]
        osc_dn = f["oscillations/lower_SB_osc_norm"][()]
        osc_sum = f["oscillations/sum_SB_osc_norm"][()]

        # sideband labeling
        below = f["sidebands/below_harmonic"][()].astype(int)
        above = f["sidebands/above_harmonic"][()].astype(int)
        sign  = f["sidebands/sign_pm"][()].astype("U1")  # '+'/'-'
        n_traces = osc_up.shape[0]

        # labels
        x_label = f["axes"].attrs.get("x_label", "Delay")
        x_units = f["axes"].attrs.get("x_units", "arb.")
        x_axis_label = f"{x_label} ({x_units})"
        ylim = f.attrs.get("energy_ylim_eV", (float(E.min()), float(E.max())))
        xlim = (float(x[0]), float(x[-1]))

    # --- figure layout like your experimental_plot() ---
    fig = plt.figure(figsize=(10, 12))
    height_ratios = [3, 0.6] + [1]*n_traces
    gs = GridSpec(1 + 1 + n_traces, 3,
                  width_ratios=[1, 1, 0.05],
                  height_ratios=height_ratios,
                  hspace=0.00, wspace=0.05,
                  figure=fig)

    # Heatmap (a)
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = NonUniformImage(ax1, interpolation="nearest",
                          extent=(*xlim, *ylim), cmap=cmap)
    im1.set_data(x, E, img_up.T)   # transpose for NonUniformImage
    ax1.add_image(im1)
    ax1.set_xlim(xlim); ax1.set_ylim(ylim)
    ax1.set_xlabel(x_axis_label)
    ax1.set_ylabel("Kinetic energy (eV)")
    ax1.text(0.03, 0.95, "(a)", transform=ax1.transAxes,
             ha="left", va="top", color="white")
    im1.set_clim(0, 1)

    # Heatmap (b)
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    im2 = NonUniformImage(ax2, interpolation="nearest",
                          extent=(*xlim, *ylim), cmap=cmap)
    im2.set_data(x, E, img_dn.T)
    ax2.add_image(im2)
    ax2.set_xlim(xlim); ax2.set_ylim(ylim)
    ax2.set_xlabel(x_axis_label)
    ax2.text(0.03, 0.95, "(b)", transform=ax2.transAxes,
             ha="left", va="top", color="white")
    im2.set_clim(0, 1)
    plt.setp(ax2.get_yticklabels(), visible=False)

    # Colorbar
    cax = fig.add_subplot(gs[0, 2])
    fig.colorbar(im1, cax=cax)

    # Line panels (c..)
    line_axes = []
    for i in range(n_traces):
        labelstr = rf"$\mathrm{{SB}}_{{{below[i]},{above[i]}}}^{{({sign[i]})}}$"
        ax = fig.add_subplot(gs[2+i, :])
        ax.set_xlim(xlim)

        ax.plot(x, osc_up[i], "^-", c="b", ms=4, lw=0.5)
        ax.plot(x, osc_dn[i], "v-", c="r", ms=4, lw=0.5)
        ax.plot(x, osc_sum[i], "o", c="gray", ms=1.5, lw=0.3, label=labelstr)

        ax.legend(loc="upper left", handlelength=0.3, numpoints=1)
        line_axes.append(ax)

        # panel letters on right: (c), (d), ...
        panel_letter = chr(ord("c") + i)
        ax.text(0.985, 0.93, f"({panel_letter})",
                transform=ax.transAxes, ha="right", va="top",
                bbox=dict(boxstyle="round", facecolor="white",
                          alpha=0.9, edgecolor="none", pad=0.3))

    for ax in line_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
    line_axes[-1].set_xlabel(x_axis_label)

    fig.tight_layout()
    plt.show()


# ----------------------------
# Example usage
# ----------------------------
h5file = r"D:\2SB_RABBITT_beamtime\zenodo_exports\RABBITT_CEP_trace_figdata.h5"
plot_rabbitt_from_h5(h5file, cmap="cmr.pride")   # or "viridis"

#%% 12) Phase-difference check: is top vs bottom really ~pi shifted?

# # -------------------------------
# # DELAY scan - BEFORE correction
# # -------------------------------
# print("\n" + "="*80)
# print("DELAY scan - BEFORE correction: phase difference check")
# print("="*80)

# delay_unc_up.phases_cosine()     # fits each SB oscillation, stores phases in delay_unc_up.phases
# delay_unc_down.phases_cosine()   # fits each SB oscillation, stores phases in delay_unc_down.phases

# n = min(len(delay_unc_up.phases), len(delay_unc_down.phases))
# phi_up = delay_unc_up.phases[:n]
# phi_dn = delay_unc_down.phases[:n]
# sb_labels = delay_unc_up.n_sidebands[:n]

# # wrapped phase difference in [-pi, pi]
# delta_phi = np.angle(np.exp(1j * (phi_dn - phi_up)))

# # deviation from ideal pi-shift
# # if exactly +pi or -pi -> this becomes 0
# dev_from_pi = np.angle(np.exp(1j * ((phi_dn - phi_up) - np.pi)))
# abs_dev_from_pi = np.abs(dev_from_pi)

# print("\nDELAY BEFORE: phase comparison")
# for i in range(n):
#     print(f"SB {sb_labels[i]:5.2f} | "
#           f"phi_up = {phi_up[i]:6.3f} rad | "
#           f"phi_dn = {phi_dn[i]:6.3f} rad | "
#           f"delta = {delta_phi[i]:6.3f} rad ({delta_phi[i]*180/np.pi:6.1f} deg) | "
#           f"|delta-pi| = {abs_dev_from_pi[i]:6.3f} rad ({abs_dev_from_pi[i]*180/np.pi:6.1f} deg)")

# plt.figure(figsize=(8,4))
# plt.plot(sb_labels, abs_dev_from_pi * 180/np.pi, 'o-', label='Before correction')
# plt.axhline(0, color='k', ls='--', lw=1)
# plt.xlabel('Sideband order')
# plt.ylabel('|deviation from pi| [deg]')
# plt.title('DELAY scan: top/bottom phase mismatch BEFORE correction')
# plt.grid(alpha=0.3)
# plt.legend()
# plt.tight_layout()
# plt.show()


# # ------------------------------
# # DELAY scan - AFTER correction
# # ------------------------------
# print("\n" + "="*80)
# print("DELAY scan - AFTER correction: phase difference check")
# print("="*80)

# delay_cor_up.phases_cosine()
# delay_cor_down.phases_cosine()

# n = min(len(delay_cor_up.phases), len(delay_cor_down.phases))
# phi_up = delay_cor_up.phases[:n]
# phi_dn = delay_cor_down.phases[:n]
# sb_labels = delay_cor_up.n_sidebands[:n]

# delta_phi_cor = np.angle(np.exp(1j * (phi_dn - phi_up)))
# dev_from_pi_cor = np.angle(np.exp(1j * ((phi_dn - phi_up) - np.pi)))
# abs_dev_from_pi_cor = np.abs(dev_from_pi_cor)

# print("\nDELAY AFTER: phase comparison")
# for i in range(n):
#     print(f"SB {sb_labels[i]:5.2f} | "
#           f"phi_up = {phi_up[i]:6.3f} rad | "
#           f"phi_dn = {phi_dn[i]:6.3f} rad | "
#           f"delta = {delta_phi_cor[i]:6.3f} rad ({delta_phi_cor[i]*180/np.pi:6.1f} deg) | "
#           f"|delta-pi| = {abs_dev_from_pi_cor[i]:6.3f} rad ({abs_dev_from_pi_cor[i]*180/np.pi:6.1f} deg)")

# plt.figure(figsize=(8,4))
# plt.plot(sb_labels, abs_dev_from_pi * 180/np.pi, 'o-', label='Before correction')
# plt.plot(sb_labels, abs_dev_from_pi_cor * 180/np.pi, 'o-', label='After correction')
# plt.axhline(0, color='k', ls='--', lw=1)
# plt.xlabel('Sideband order')
# plt.ylabel('|deviation from pi| [deg]')
# plt.title('DELAY scan: top/bottom phase mismatch BEFORE vs AFTER')
# plt.grid(alpha=0.3)
# plt.legend()
# plt.tight_layout()
# plt.show()
# #%% 11) Quantify whether the gray sum got flatter (RMS metric)
# def gray_sum_rms(up_obj, down_obj, n_traces=5):
#     n = min(n_traces, len(up_obj.SB_oscillation), len(down_obj.SB_oscillation))
#     gray = up_obj.SB_oscillation[:n] + down_obj.SB_oscillation[:n]
#     gray_centered = gray - np.mean(gray, axis=1, keepdims=True)
#     rms = np.sqrt(np.mean(gray_centered**2, axis=1))
#     return rms

# rms_delay_before = gray_sum_rms(delay_unc_up, delay_unc_down, n_traces=5)
# rms_delay_after  = gray_sum_rms(delay_cor_up, delay_cor_down, n_traces=5)

# rms_CEP_before   = gray_sum_rms(CEP_unc_up, CEP_unc_down, n_traces=5)
# rms_CEP_after    = gray_sum_rms(CEP_cor_up, CEP_cor_down, n_traces=5)

# print("\nGray-sum flatness (RMS): smaller = flatter\n")

# print("DELAY scan:")
# for i in range(len(rms_delay_before)):
#     sb = delay_cor_up.n_sidebands[i]
#     print(f"  SB {sb:5.2f}   before = {rms_delay_before[i]:.4e}   after = {rms_delay_after[i]:.4e}")

# print("\nCEP scan:")
# for i in range(len(rms_CEP_before)):
#     sb = CEP_cor_up.n_sidebands[i]
#     print(f"  SB {sb:5.2f}   before = {rms_CEP_before[i]:.4e}   after = {rms_CEP_after[i]:.4e}")