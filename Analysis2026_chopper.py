import sys
import os
import copy
import glob
import json
import logging
import re
import threading
import time
import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.gridspec import GridSpec

from scipy.special import erf, erfc, erfcx
from scipy.optimize import curve_fit, OptimizeWarning

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QFileDialog,
    QVBoxLayout, QHBoxLayout, QWidget, QMessageBox,
    QLabel, QDoubleSpinBox, QProgressBar, QSpinBox,
    QComboBox, QCheckBox, QGroupBox, QGridLayout,
    QLineEdit, QScrollArea, QDialog, QDialogButtonBox,
    QWizard, QWizardPage, QFrame
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QDoubleValidator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
# a very small window cannot hold the layout; matplotlib then just draws without it
warnings.filterwarnings("ignore", message="constrained_layout not applied")
logger = logging.getLogger(__name__)

# Chopper version: own settings file and cache, so it never mixes with the non-chopper app
CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".tof_explorer_chopper_config.json")
CACHE_NAME = "processed_cache_chopper.npz"

# The three data sets of every chopper step (all per shot):
#   TOF_n.dat  pump on ("tot") and pump off ("base"),   XUV_n.dat  pump on - pump off ("sub")
SET_KEYS = ("tot", "base", "sub")
SET_LABELS = {"tot": "Pump-probe (pump on)", "base": "Baseline (pump off)", "sub": "Baseline subtracted (on − off)"}
SET_SHORT = {"tot": "pump on", "base": "pump off", "sub": "on − off"}
CHANNELS = ("analog", "counting")

DEFAULT_SETTINGS = {
    "calibration": {
        "TOF_OFFSET_NS": 16.0,       # TOF_shift from the notebook
        "WORK_FUNCTION_EV": 0.5,     # E0 from the notebook
        "FLIGHT_DISTANCE_M": 0.768,  # L from the notebook (Johan's thesis)
        "HARMONIC": 19,              # 19 x 1239.84/795 nm = 29.63 eV (old default 29.6 eV)
        "FUNDAMENTAL_NM": 795.0,
        "PHOTON_ENERGY_EV": 29.63,
        "JACOBIAN": True,            # intensity per eV on energy axes
    },
    # colour settings per data set; the on - off difference has both signs, so it gets a
    # diverging colormap centred on zero
    "plots": {
        "Viewer tot": {"cmap": "viridis", "vmin": 0.0, "vmax": 0.4},
        "Viewer base": {"cmap": "viridis", "vmin": 0.0, "vmax": 0.4},
        "Viewer sub": {"cmap": "RdBu_r", "vmin": -0.5, "vmax": 0.5},
        "Raw Avg [tot]": {"cmap": "viridis", "vmin": 0.0, "vmax": 0.4},
        "Folded [tot]": {"cmap": "viridis", "vmin": 0.0, "vmax": 0.4},
        "SC Corrected [tot]": {"cmap": "viridis", "vmin": 0.0, "vmax": 0.4},
        "SC Corr BE [tot]": {"cmap": "viridis", "vmin": 0.0, "vmax": 0.4},
        "Raw Avg [sub]": {"cmap": "RdBu_r", "vmin": -0.5, "vmax": 0.5},
        "Folded [sub]": {"cmap": "RdBu_r", "vmin": -0.5, "vmax": 0.5},
        "SC Corrected [sub]": {"cmap": "RdBu_r", "vmin": -0.5, "vmax": 0.5},
        "SC Corr BE [sub]": {"cmap": "RdBu_r", "vmin": -0.5, "vmax": 0.5},
    },
    "fit": {
        "t0_fixed_mm": 142.378,
    },
    "ui": {
        "colormaps": ["viridis", "plasma", "inferno", "magma", "jet", "gray", "cividis", "RdBu_r", "coolwarm", "seismic"],
        "viewer_set": "tot",
        "last_folder": "",
        "auto_watch": False,
        "invert_sign": False,
    },
    "analysis": {
        "dataset": "sub",
        "file_start": 0,
        "file_stop": -1,           # -1: up to the newest file
        "scans": "all",
        "directions": "both",
        "model": "two_exp",
        "sc_correction": True,
        "baseline_first_delay": False,
        "map_tof_min_ns": 200.0,
        "map_tof_max_ns": 600.0,
        "edge_detection": {
            "tof_min_ns": 360.0,
            "tof_max_ns": 395.0,
            "level": 35.0
        },
        "fft": {
            "enabled": True,
            "channel": "AVG",
            "file_start": 0,
            "file_end": -1,
            "tof_min_ns": 100.0,
            "tof_max_ns": 500.0
        },
        "fitting": {
            "tof_min_ns": 370.0,
            "tof_max_ns": 400.0
        }
    }
}


def _deep_merge(base, override):
    """Copy of `base` with `override` merged in at every level (keys missing in an old config keep their defaults)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_settings():
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r") as f:
                data = json.load(f)
            return _deep_merge(DEFAULT_SETTINGS, data)
        except Exception as e:
            logger.warning(f"Failed to load settings: {e}")
    return copy.deepcopy(DEFAULT_SETTINGS)


def save_settings(settings):
    try:
        with open(CONFIG_PATH, "w") as f:
            json.dump(settings, f, indent=2)
        logger.info(f"Settings saved to {CONFIG_PATH}")
    except Exception as e:
        logger.error(f"Failed to save settings: {e}")


def gaussian_profile(x, amp, center, sigma, offset):
    """Gaussian function for profile peak fitting"""
    return amp * np.exp(-(x - center)**2 / (2 * sigma**2)) + offset


def calculate_fwhm(sigma):
    """Calculate FWHM from Gaussian sigma"""
    return 2 * np.sqrt(2 * np.log(2)) * sigma


def _safe_float(value, default=0.0):
    try:
        return float(value) if value is not None else float(default)
    except Exception:
        return float(default)


def file_number(filepath):
    """Numeric index of TOF_<n>.dat (so TOF_2 sorts before TOF_10)."""
    m = re.search(r"(\d+)", os.path.basename(filepath))
    return int(m.group(1)) if m else 0


def list_tof_files(folder):
    return sorted(glob.glob(os.path.join(folder, "TOF*.dat")), key=file_number)


GLOBAL_SETTINGS = load_settings()


class PhysicalConstants:
    ELECTRON_MASS = 9.1093837e-31
    ELEMENTARY_CHARGE = 1.602176634e-19
    SPEED_OF_LIGHT = 299792458.0
    HC_EV_NM = 1239.841984  # h*c in eV*nm


class CalibrationConstants:
    """Energy calibration; every value defaults to the saved settings."""

    def __init__(self, TOF_OFFSET_NS=None, WORK_FUNCTION_EV=None, FLIGHT_DISTANCE_M=None,
                 PHOTON_ENERGY_EV=None, JACOBIAN=None):
        cal = GLOBAL_SETTINGS["calibration"]
        self.TOF_OFFSET_NS = _safe_float(TOF_OFFSET_NS, cal["TOF_OFFSET_NS"])
        self.WORK_FUNCTION_EV = _safe_float(WORK_FUNCTION_EV, cal["WORK_FUNCTION_EV"])
        self.FLIGHT_DISTANCE_M = _safe_float(FLIGHT_DISTANCE_M, cal["FLIGHT_DISTANCE_M"])
        self.PHOTON_ENERGY_EV = _safe_float(PHOTON_ENERGY_EV, cal["PHOTON_ENERGY_EV"])
        self.JACOBIAN = bool(cal["JACOBIAN"] if JACOBIAN is None else JACOBIAN)


def tof_to_ke(tof_ns, calibration: CalibrationConstants):
    """KE (eV) of each TOF value (ns): KE = 0.5*m*(L/(t - t0))^2. Samples at or before t0 get NaN."""
    arr = np.asarray(tof_ns, dtype=float)
    tof_shifted = arr - calibration.TOF_OFFSET_NS
    with np.errstate(divide="ignore", invalid="ignore"):
        v = calibration.FLIGHT_DISTANCE_M / (tof_shifted * 1e-9)
        ke_eV = 0.5 * PhysicalConstants.ELECTRON_MASS * v**2 / PhysicalConstants.ELEMENTARY_CHARGE
    # Before the offset the squared velocity would rise again and fold the axis back
    return np.where(tof_shifted > 0, ke_eV, np.nan)


def tof_to_binding_energy(tof_ns, photon_energy_eV, calibration: CalibrationConstants):
    """BE = hv - KE - W."""
    return _safe_float(photon_energy_eV) - tof_to_ke(tof_ns, calibration) - calibration.WORK_FUNCTION_EV


def tof_jacobian(tof_ns, calibration: CalibrationConstants):
    """|dt/dE| in ns per eV: (t - t0)^3 / (m L^2). NaN at or before t0."""
    t = (np.asarray(tof_ns, dtype=float) - calibration.TOF_OFFSET_NS) * 1e-9
    with np.errstate(invalid="ignore", over="ignore"):
        jac = t**3 / (PhysicalConstants.ELECTRON_MASS * calibration.FLIGHT_DISTANCE_M**2)  # s per J
        jac = jac * PhysicalConstants.ELEMENTARY_CHARGE * 1e9                            # ns per eV
    return np.where(t > 0, jac, np.nan)


def energy_density_factor(tof_ns, calibration: CalibrationConstants):
    """Multiply an intensity per TOF sample by this to get intensity per eV.

    (intensity / sample) / (ns / sample) * (ns / eV) = intensity / eV.
    Same correction as the notebook's KE spectrum (t^3 / (m L^2)), with the TOF offset.
    """
    tof = np.asarray(tof_ns, dtype=float)
    dt = np.abs(np.gradient(tof)) if tof.size > 1 else np.ones_like(tof)
    with np.errstate(invalid="ignore", divide="ignore"):
        return tof_jacobian(tof, calibration) / dt


def read_log(folder_path):
    """log.dat as an (n, 3) array [step, lab time (s), stage (mm)], or None.

    During an acquisition the last line can be half written: a last line without its newline,
    and any line that is not at least three numbers, is skipped instead of making the whole
    log unreadable (which used to switch the analysis to 'no log.dat, no folding')."""
    log_path = os.path.join(folder_path, "log.dat")
    if not os.path.exists(log_path):
        return None
    try:
        with open(log_path) as f:
            text = f.read()
    except OSError as e:
        logger.warning(f"Could not read {log_path}: {e}")
        return None
    lines = text.split("\n")
    if not text.endswith("\n"):
        lines = lines[:-1]  # still being written
    rows, skipped = [], 0
    for line in lines:
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        try:
            vals = [float(v) for v in parts[:3]]
        except ValueError:
            skipped += 1
            continue
        if len(vals) < 3:
            skipped += 1
            continue
        rows.append(vals)
    if skipped:
        logger.info(f"{log_path}: {skipped} incomplete line(s) skipped")
    return np.array(rows) if rows else None


def delays_from_log(LOG, l0_mm):
    """Notebook 'Data loading': Npts = max(step)//2 + 1, t = 2 (l - l0) / c."""
    Npts = int(np.max(LOG[:, 0]) // 2) + 1
    l_mm = LOG[0:Npts, 2]
    t_fs = (l_mm - l0_mm) * 1e-3 / PhysicalConstants.SPEED_OF_LIGHT * 2 * 1e15
    labtime = LOG[:, 1] - LOG[0, 1]
    return Npts, l_mm, t_fs, labtime


def load_log_file(folder_path, l0_mm=None):
    """Returns Npts, l_mm, t_fs, labtime (all None without a readable log.dat)."""
    LOG = read_log(folder_path)
    if LOG is None:
        logger.warning(f"log.dat not found or unreadable in {folder_path}")
        return None, None, None, None
    if l0_mm is None:
        l0_mm = GLOBAL_SETTINGS["fit"].get("t0_fixed_mm", 142.378)
    Npts, l_mm, t_fs, labtime = delays_from_log(LOG, float(l0_mm))
    logger.info(f"log.dat: {LOG.shape[0]} lines, Npts={Npts}, delays {np.min(t_fs):.1f} to {np.max(t_fs):.1f} fs")
    return Npts, l_mm, t_fs, labtime


def read_tof_file(fpath):
    """TOF_<n>.dat -> DataFrame. Any run of spaces/tabs separates columns (like np.loadtxt).

    A line cut in the middle (file still being written) gives empty cells: that raises
    ValueError, so the file is retried at the next update instead of entering as NaN."""
    # round_trip: the same numbers as np.loadtxt, to the last digit (files written with %.18e)
    df = pd.read_csv(fpath, comment="#", sep=r"\s+", header=None, float_precision="round_trip")
    if df.isna().values.any():
        raise ValueError("has an incomplete line (still being written?)")
    return df


def save_npz_atomic(path, **arrays):
    """Write to a temporary file and rename it, so a crash never leaves a broken cache behind."""
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


class CacheWriter:
    """Saves the cache in a background thread, so a live update does not freeze the window.

    Requests that arrive while a save is running are merged: only the newest state is written.
    The arrays are never changed in place by the app (appends and subtractions make new arrays),
    so they can be handed over without copying."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pending = None
        self._thread = None

    def save(self, path, arrays):
        with self._lock:
            self._pending = (path, arrays)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()

    def _run(self):
        while True:
            with self._lock:
                job, self._pending = self._pending, None
                if job is None:
                    self._thread = None
                    return
            try:
                save_npz_atomic(job[0], **job[1])
            except Exception as e:
                logger.warning(f"Cache not saved: {e}")

    def wait(self, timeout=60.0):
        t = self._thread
        if t is not None:
            t.join(timeout)


SETTLE_S = 2.0  # a newest file changed less than this ago may still be being written


def file_settled(path, newest):
    """True unless `path` is the newest file and was modified less than SETTLE_S ago.

    Files before the newest one are complete, because the acquisition writes them in order."""
    if not newest or not os.path.exists(path):
        return True
    try:
        return time.time() - os.path.getmtime(path) >= SETTLE_S
    except OSError:
        return False


def reduce_columns(x, M, max_cols=None):
    """Average neighbouring columns so that at most max_cols are drawn (keeps the signal, unlike striding)."""
    max_cols = max_cols or MAX_DISPLAY_COLS
    n = M.shape[1]
    if n <= max_cols:
        return np.asarray(x, float), M
    step = int(np.ceil(n / max_cols))
    m = n // step
    xr = np.asarray(x[:m * step], float).reshape(m, step).mean(axis=1)
    Mr = M[:, :m * step].reshape(M.shape[0], m, step).mean(axis=2)
    return xr, Mr


def normalise_max_abs(M):
    d = float(np.nanmax(np.abs(M))) if np.size(M) else 0.0
    return M / d if d > 0 and np.isfinite(d) else M


MAX_DISPLAY_COLS = 1400


def xuv_path(tof_path):
    """XUV file of a step: the acquisition writes it with 'TOF' replaced by 'XUV' in the name."""
    d, b = os.path.split(tof_path)
    return os.path.join(d, b.replace("TOF", "XUV", 1))


def companion_files(tof_path):
    """Files written for one step: TOF_n.dat and XUV_n.dat."""
    return [tof_path, xuv_path(tof_path)]


def read_header(path):
    """First header line as numbers (Fullscale, Offset, AccOver, CountTh, PumpTh, Npumpon, Npumpoff)
    and the column names of the second header line ('raw, per shot: time[ns] counts_on ...')."""
    nums, names = {}, None
    with open(path) as f:
        first, second = f.readline(), f.readline()
    if first.startswith("#"):
        nums = {k: float(v) for k, v in re.findall(r"(\w+):\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", first)}
    if second.startswith("#") and ":" in second:
        names = [re.sub(r"\[.*?\]", "", n) for n in second.split(":", 1)[1].split()]
    return nums, names


_TOF_COLUMNS = {"counts_on": ("tot", "counting"), "counts_off": ("base", "counting"),
                "avg_on": ("tot", "analog"), "avg_off": ("base", "analog")}
_XUV_COLUMNS = {"counts_on-off": ("sub", "counting"), "avg_on-off": ("sub", "analog")}


def read_chopper_step(tof_path, n_rows=None):
    """One delay step: TOF_n.dat (pump on, pump off) and XUV_n.dat (on - off), all per shot.

    Columns are taken from the header's column names; without them, from the column count as in
    the ChopperTemplate notebook (TOF: time, CNT on, CNT off, AVG on, AVG off; XUV: time, CNT on-off,
    AVG on-off; averaging mode: TOF time, AVG on, AVG off and XUV time, AVG on-off).
    Without an XUV file the difference is computed as on - off (what the acquisition writes).
    """
    df = read_tof_file(tof_path)
    if n_rows is not None and df.shape[0] != n_rows:
        raise ValueError(f"has {df.shape[0]} rows instead of {n_rows} (still being written?)")
    nums, names = read_header(tof_path)
    cols = {}
    if names and len(names) == df.shape[1]:
        cols = {_TOF_COLUMNS[n]: j for j, n in enumerate(names) if n in _TOF_COLUMNS}
    if not cols:
        if df.shape[1] >= 5:
            cols = {("tot", "counting"): 1, ("base", "counting"): 2, ("tot", "analog"): 3, ("base", "analog"): 4}
        elif df.shape[1] == 3:
            cols = {("tot", "analog"): 1, ("base", "analog"): 2}
        else:
            raise ValueError(f"has {df.shape[1]} columns; a chopper TOF file has 5 (counting) or 3 (averaging)")
    vals = {k: df.iloc[:, j].to_numpy(dtype=float) for k, j in cols.items()}
    n = df.shape[0]
    has_counting = ("tot", "counting") in vals
    sub_from_xuv = False
    xp = xuv_path(tof_path)
    if os.path.exists(xp):
        dx = read_tof_file(xp)
        if dx.shape[0] != n:
            raise ValueError(f"its XUV file has {dx.shape[0]} rows instead of {n} (still being written?)")
        _, xnames = read_header(xp)
        xcols = {}
        if xnames and len(xnames) == dx.shape[1]:
            xcols = {_XUV_COLUMNS[nm]: j for j, nm in enumerate(xnames) if nm in _XUV_COLUMNS}
        if not xcols:
            xcols = ({("sub", "counting"): 1, ("sub", "analog"): 2} if dx.shape[1] >= 3 else
                     {("sub", "analog"): 1} if dx.shape[1] == 2 else {})
        for k, j in xcols.items():
            vals[k] = dx.iloc[:, j].to_numpy(dtype=float)
        sub_from_xuv = bool(xcols)
    for ch in CHANNELS:
        if ("tot", ch) in vals and ("sub", ch) not in vals:
            vals[("sub", ch)] = vals[("tot", ch)] - vals[("base", ch)]
    if not has_counting:  # averaging mode: no counting columns
        for sk in SET_KEYS:
            vals[(sk, "counting")] = np.zeros(n)
    return {"tof": df.iloc[:, 0].to_numpy(dtype=float), "vals": vals, "has_counting": has_counting,
            "labelled": bool(names) or "Npumpon" in nums, "ncols": int(df.shape[1]),
            "sub_from_xuv": sub_from_xuv, "n_on": nums.get("Npumpon", np.nan), "n_off": nums.get("Npumpoff", np.nan)}


def empty_sets():
    return {sk: {ch: [] for ch in CHANNELS} for sk in SET_KEYS}


def data_view(data, set_key, for_analysis=False):
    """One data set in the layout the analysis expects ({'tof', 'analog', 'counting', ...}).

    For the analysis of files without counting columns (averaging mode), 'counting' is the
    sign-flipped AVG, since every analysis step works on the counting channel."""
    S = data["sets"][set_key]
    counting = S["counting"]
    if for_analysis and not data.get("has_counting", True):
        counting = -S["analog"]
    return {"tof": data["tof"], "analog": S["analog"], "counting": counting, "folder": data.get("folder"),
            "first_file_number": data.get("first_file_number", 0), "set_key": set_key}


def n_files_of(data):
    return int(data["sets"]["tot"]["analog"].shape[0])


def save_chopper_cache(folder, data, sets=None, writer=None):
    """Cache of the raw data sets; with a CacheWriter it is written in the background."""
    sets = sets or data["sets"]
    arrays = {f"{sk}_{ch}": sets[sk][ch] for sk in SET_KEYS for ch in CHANNELS}
    arrays.update(tof=data["tof"], n_on=data["n_on"], n_off=data["n_off"],
                  has_counting=np.array(data.get("has_counting", True)),
                  sub_from_xuv=np.array(data.get("sub_from_xuv", True)))
    path = os.path.join(folder, CACHE_NAME)
    if writer is not None:
        writer.save(path, arrays)
    else:
        save_npz_atomic(path, **arrays)


class FastLoader(QThread):
    """Reads TOF_n.dat + XUV_n.dat pairs into six matrices (files x TOF samples)."""
    progress = pyqtSignal(int)
    finished = pyqtSignal(dict)

    def __init__(self, folder_path):
        super().__init__()
        self.folder_path = folder_path

    _extract_file_number = staticmethod(file_number)

    def run(self):
        try:
            files = list_tof_files(self.folder_path)
            if not files:
                raise FileNotFoundError("No TOF*.dat files found")
            cache_file = os.path.join(self.folder_path, CACHE_NAME)
            if os.path.exists(cache_file):
                self.progress.emit(10)
                try:
                    c = np.load(cache_file)
                    if c["tot_analog"].shape[0] <= len(files):
                        data = {"tof": c["tof"], "n_on": c["n_on"], "n_off": c["n_off"],
                                "has_counting": bool(c["has_counting"]), "sub_from_xuv": bool(c["sub_from_xuv"]),
                                "sets": {sk: {ch: c[f"{sk}_{ch}"] for ch in CHANNELS} for sk in SET_KEYS},
                                "folder": self.folder_path, "cached": True, "stopped_at": None,
                                "first_file_number": file_number(files[0])}
                        self.progress.emit(100)
                        self.finished.emit(data)
                        return
                    logger.warning("Cache has more files than the folder; re-reading the files")
                except Exception:
                    logger.warning("Cache exists but failed to load; re-reading the files")

            # Every row must be the step with the same number, so reading stops at the first
            # step that cannot be used (typically the one being written during acquisition).
            sets, n_on, n_off = empty_sets(), [], []
            tof_axis, has_counting, xuv_all, stopped_at = None, None, True, None
            first_no = file_number(files[0])
            for i, fpath in enumerate(files):
                if file_number(fpath) != first_no + i:
                    stopped_at = (fpath, f"TOF_{first_no + i}.dat is missing (file numbers must be consecutive)")
                    break
                if not all(file_settled(p, i == len(files) - 1) for p in companion_files(fpath)):
                    stopped_at = (fpath, "was written less than 2 s ago (still being written?)")
                    break
                try:
                    step = read_chopper_step(fpath, None if tof_axis is None else tof_axis.size)
                except Exception as e:
                    stopped_at = (fpath, str(e))
                    break
                if tof_axis is None:
                    if not step["labelled"] and step["ncols"] == 3:
                        raise RuntimeError(
                            f"{os.path.basename(fpath)} has 3 columns and no pump shot counts in its header, so it "
                            "looks like non-chopper data (time, AVG, CNT); its XUV files would be read as on − off. "
                            "Open this folder with Analysis2026.py.")
                    tof_axis, has_counting = step["tof"], step["has_counting"]
                elif step["has_counting"] != has_counting:
                    stopped_at = (fpath, "switches between counting and averaging mode")
                    break
                for (sk, ch), v in step["vals"].items():
                    sets[sk][ch].append(v)
                n_on.append(step["n_on"])
                n_off.append(step["n_off"])
                xuv_all &= step["sub_from_xuv"]
                self.progress.emit(int(80 * (i + 1) / len(files)))
            if tof_axis is None:
                raise RuntimeError(f"No usable step: {os.path.basename(stopped_at[0])} {stopped_at[1]}"
                                   if stopped_at else "No valid TOF data files could be parsed")
            if stopped_at:
                logger.warning(f"Stopped reading at {os.path.basename(stopped_at[0])}: {stopped_at[1]}")
            data = {"tof": tof_axis, "n_on": np.array(n_on, float), "n_off": np.array(n_off, float),
                    "has_counting": bool(has_counting), "sub_from_xuv": bool(xuv_all),
                    "sets": {sk: {ch: np.vstack(sets[sk][ch]) for ch in CHANNELS} for sk in SET_KEYS},
                    "folder": self.folder_path, "cached": False, "first_file_number": first_no,
                    "stopped_at": (os.path.basename(stopped_at[0]), stopped_at[1]) if stopped_at else None}
            save_chopper_cache(self.folder_path, data)
            self.progress.emit(100)
            self.finished.emit(data)
        except Exception as e:
            logger.exception("FastLoader failed")
            self.finished.emit({"error": str(e)})


# ============================================================================
# Analysis helpers (same steps as NewTemplate.ipynb)
# ============================================================================

def tof_window(tof_axis, ns_min, ns_max):
    """Column slice [i1, i2) for a TOF range given in ns.

    Uses the TOF axis read from the files, so it is right whatever TOF[0] is.
    For the usual axis TOF[i] = 0.8*i ns it gives exactly the notebook's
    int(ns * POINTS_PER_NS) indices.
    """
    tof_axis = np.asarray(tof_axis, dtype=float)
    n = tof_axis.size
    lo, hi = sorted((float(ns_min), float(ns_max)))
    eps = 1e-6  # ns; keeps e.g. 0.8*425 = 340.00000000000006 on the right side of 340
    i1 = int(np.searchsorted(tof_axis, lo + eps, side="right")) - 1
    i2 = int(np.searchsorted(tof_axis, hi + eps, side="right")) - 1
    if hi >= tof_axis[-1]:
        i2 = n
    i1 = max(0, min(i1, n - 1))
    i2 = max(i1 + 1, min(i2, n))
    return i1, i2


def parse_scan_set(spec):
    """'all' -> None, '1-3,6-9,11' -> [1, 2, 3, 6, 7, 8, 9, 11] (notebook SCAN_SET syntax)."""
    s = (spec or "").replace(" ", "").lower()
    if s in ("", "all", "*"):
        return None
    ids = set()
    for part in s.split(","):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)-(\d+)", part)
        if m:
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            ids.update(range(a, b + 1))
        elif part.isdigit():
            ids.add(int(part))
        else:
            raise ValueError(f"Cannot read scan selection '{spec}'. Use 'all' or e.g. '1-3,6-9,11'.")
    return sorted(i for i in ids if i >= 1)


def _compact_ids(ids):
    """[1,2,3,6,7,9] -> '1-3,6-7,9'."""
    ids = sorted(ids or [])
    out, i = [], 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        out.append(str(ids[i]) if i == j else f"{ids[i]}-{ids[j]}")
        i = j + 1
    return ",".join(out)


def scan_layout(LOG, first_file_number, n_files, l0_mm):
    """Where every loaded file sits in the stage scan, from log.dat (log line n = file TOF_n).

    A scan is one round trip of the stage: the step counter (log column 0) starts again at 0
    for every scan. Inside a scan the first sweep is 'forward' and the way back 'backward',
    decided from the logged stage position (column 2), so a turning point that belongs to
    one sweep, or sweeps of different length, need no assumption.
    Each file is given the nearest stage position of the reference sweep (the forward sweep
    of the first complete scan). Returns a dict of per-file arrays and the scan structure.
    """
    off = int(first_file_number)
    step, x_all = LOG[:, 0], LOG[:, 2]
    n_lines = LOG.shape[0]
    reset = np.r_[True, step[1:] < step[:-1]]
    run_all = np.cumsum(reset)
    fwd_all = np.zeros(n_lines, bool)
    sizes = {}
    for r in np.unique(run_all):
        idx = np.where(run_all == r)[0]
        sizes[int(r)] = idx.size
        # direction of the move that brought the stage to each line; a line without a move
        # (first line, or a position measured twice, e.g. the turning point) takes the direction
        # of the next move, or of the previous one at the end of the scan
        d = np.r_[0.0, np.sign(np.diff(x_all[idx]))]
        nz = d[d != 0]
        first_dir = nz[0] if nz.size else 1.0
        nxt = 0.0
        for j in range(idx.size - 1, -1, -1):
            if d[j] != 0:
                nxt = d[j]
            elif nxt != 0:
                d[j] = nxt
        prev = first_dir
        for j in range(idx.size):
            if d[j] == 0:
                d[j] = prev
            prev = d[j]
        fwd_all[idx] = d == first_dir
    n_valid = max(0, min(int(n_files), n_lines - off))
    sl = slice(off, off + n_valid)
    run, fwd, x = run_all[sl], fwd_all[sl], x_all[sl]

    # scans whose every log line has a loaded file
    run_ids = sorted(sizes)
    # usual scan length: most common size, ignoring the last scan (it may still be running)
    lens = [sizes[r] for r in (run_ids[:-1] if len(run_ids) > 1 else run_ids)]
    common = max(set(lens), key=lens.count)

    def has_all_files(r):
        lines = np.where(run_all == r)[0]
        return bool(np.all((lines >= off) & (lines < off + n_valid)))

    complete = [r for r in run_ids if sizes[r] == common and has_all_files(r)]
    ref_run = complete[0] if complete else int(run[0]) if n_valid else 1
    ref_lines = np.where((run_all == ref_run) & fwd_all)[0]
    grid = np.sort(x_all[ref_lines])
    mid = 0.5 * (grid[1:] + grid[:-1])
    k = np.searchsorted(mid, x) if grid.size > 1 else np.zeros(n_valid, int)
    t_fs = (x - l0_mm) * 1e-3 / PhysicalConstants.SPEED_OF_LIGHT * 2 * 1e15
    grid_t = (grid - l0_mm) * 1e-3 / PhysicalConstants.SPEED_OF_LIGHT * 2 * 1e15

    # how a complete scan is built, and how far the way back sits from the way forward
    n_f = [int(np.sum(fwd_all[run_all == r])) for r in complete]
    n_b = [int(np.sum(~fwd_all[run_all == r])) for r in complete]
    off_fs = []
    for b in range(grid.size):
        f_t = t_fs[(k == b) & fwd]
        b_t = t_fs[(k == b) & ~fwd]
        if f_t.size and b_t.size:
            off_fs.append(b_t.mean() - f_t.mean())
    step_fs = float(np.median(np.abs(np.diff(grid_t)))) if grid.size > 1 else 0.0
    return dict(run=run, forward=fwd, x_mm=x, t_fs=t_fs, k=k, n_valid=n_valid, n_lines=n_lines,
                steps_per_scan=int(common), complete=complete, all_runs=run_ids, run_sizes=sizes,
                grid_t=grid_t, step_fs=step_fs,
                n_forward=int(np.median(n_f)) if n_f else None, n_backward=int(np.median(n_b)) if n_b else None,
                backward_offset_fs=float(np.median(off_fs)) if off_fs else None)


DIRECTIONS = ("both", "forward only", "backward only")


def select_files(layout, n_start, n_stop, spec, directions="both"):
    """Files to fold: scans (round trips) selected by `spec` inside files [n_start, n_stop).

    'all' takes every complete scan in the range. A scan listed explicitly is used even if
    unfinished (with a note). Returns (scan_ids, boolean mask over the files with a log line, notes).
    """
    nv = layout["n_valid"]
    a, b = max(0, int(n_start)), min(int(n_stop), nv)
    if b <= a:
        raise ValueError(f"The last file ({n_stop}) must come after the first ({n_start}); "
                         f"{nv} files have a line in log.dat.")
    rows = np.arange(nv)
    in_range = (rows >= a) & (rows < b)
    run = layout["run"]
    complete_in_range = [r for r in layout["complete"] if np.all(in_range[run == r]) and np.any(run == r)]
    notes = []
    wanted = parse_scan_set(spec)
    if wanted is None:
        ids = complete_in_range
        partial = sorted(set(run[in_range].tolist()) - set(ids))
        if partial:
            notes.append(f"scan {_compact_ids(partial)} not complete in files {a}-{b - 1}, not used "
                         f"(list it explicitly to include it)")
    else:
        present = set(run[in_range].tolist())
        ids = [s for s in wanted if s in present]
        missing = [s for s in wanted if s not in present]
        if missing:
            notes.append(f"scans {_compact_ids(missing)} have no files in {a}-{b - 1}")
        unfinished = [s for s in ids if s not in complete_in_range]
        if unfinished:
            notes.append(f"scan {_compact_ids(unfinished)} is incomplete; its delays get fewer files")
    if not ids:
        raise ValueError(f"No complete scan of {layout['steps_per_scan']} steps lies in files {a}-{b - 1}. "
                         f"List an unfinished scan explicitly (e.g. '1') to use it anyway.")
    sel = in_range & np.isin(run, ids)
    if directions == "forward only":
        sel &= layout["forward"]
    elif directions == "backward only":
        sel &= ~layout["forward"]
    if not sel.any():
        raise ValueError("No file left with this direction choice.")
    return ids, sel, notes


def fold_by_position(M, layout, sel):
    """Average the selected files at each stage position, scaled to the notebook's sum.

    Each row is mean(files at that position) x (number of sweeps used), which equals the sum
    of sum_pp_scans when every sweep has one file there, and stays comparable between delays
    when a delay has fewer files (turning point, unfinished scan, unequal sweeps).
    The delay of a row is the mean measured delay of its files (backlash included).
    Returns (t_fs, folded rows, files per row, number of sweeps).
    """
    nb = layout["grid_t"].size
    k = layout["k"][sel]
    rows = np.asarray(M)[:layout["n_valid"]][sel].astype(float)
    sums = np.zeros((nb, rows.shape[1]))
    np.add.at(sums, k, rows)
    counts = np.bincount(k, minlength=nb)
    keep = counts > 0
    sweeps = {(int(r), bool(f)) for r, f in zip(layout["run"][sel], layout["forward"][sel])}
    n_sweeps = len(sweeps)
    factor = n_sweeps / counts[keep]
    t = np.bincount(k, weights=layout["t_fs"][sel], minlength=nb)[keep] / counts[keep]
    return t, sums[keep] * factor[:, None], counts[keep], n_sweeps


def describe_layout(layout):
    """Plain-language summary of the scan structure for the wizard."""
    L = layout
    out = [f"log.dat: {L['n_lines']} lines; the step counter restarts every <b>{L['steps_per_scan']}</b> steps "
           f"→ {len(L['all_runs'])} scan(s), {len(L['complete'])} complete with files loaded."]
    if L["n_forward"] is not None:
        nf, nbk = L["n_forward"], L["n_backward"]
        shape = ("the turning point belongs to the forward sweep" if nf == nbk + 2 else
                 "both sweeps visit the same positions" if nf == nbk else "the sweeps differ in length")
        out.append(f"Each scan: <b>{nf} forward + {nbk} backward</b> files ({shape}).")
    out.append(f"Folding by stage position gives <b>{L['grid_t'].size} delays</b> from {L['grid_t'].min():.0f} "
               f"to {L['grid_t'].max():.0f} fs (step ≈ {L['step_fs']:.1f} fs).")
    if L["backward_offset_fs"] is not None and L["step_fs"] > 0:
        o = L["backward_offset_fs"]
        out.append(f"Backward files sit {o:+.1f} fs ({o / L['step_fs']:+.2f} steps) from the forward files "
                   f"they are averaged with (backlash); each row uses the mean measured delay of its files.")
    return out


def pump_charge_edge(tau, a, b, c):
    return np.where(tau < 0, c, a * tau / (b + tau) + c)


def find_pump_charge(tau, M, level):
    """Space-charge edge, as in the notebook.

    edge_raw: per delay, the column (relative to the window) where M is closest to `level`
    edge_fit: a*tau/(b+tau)+c fitted to edge_raw; this is what the correction uses
    Returns (edge_fit, edge_raw, (a, b, c) or None, ok).
    """
    tau = np.asarray(tau, dtype=float)
    edge_raw = np.argmin(np.abs(np.asarray(M, dtype=float) - level), axis=1).astype(float)
    neg = tau < 0
    c0 = float(np.median(edge_raw[neg])) if neg.any() else float(edge_raw[np.argmin(tau)])
    late = tau >= np.percentile(tau, 80)
    a0 = float(np.median(edge_raw[late])) - c0
    if a0 == 0:
        a0 = 1.0
    b0 = max(float(np.ptp(tau)) / 4.0, 1.0)
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            p, _ = curve_fit(pump_charge_edge, tau, edge_raw, [a0, b0, c0], maxfev=20000)
            edge_fit = pump_charge_edge(tau, *p)
        if not np.all(np.isfinite(edge_fit)):
            raise RuntimeError("edge fit gave non-finite values")
        logger.info(f"Pump charge correction (a*tau/(b+tau)+c): a={p[0]:.3f}, b={p[1]:.3f}, c={p[2]:.3f}")
        return edge_fit, edge_raw, tuple(float(x) for x in p), True
    except Exception as e:
        logger.warning(f"Space-charge edge fit failed ({e}); no correction applied")
        return np.full_like(tau, edge_raw[0]), edge_raw, None, False


def shift_rows(M, t, edge_ref, sc_params):
    """Space-charge shift of rows at delays t with the fitted edge curve (same rule as correct_pump_charge)."""
    rM = np.array(M, dtype=float, copy=True)
    if sc_params is None:
        return rM
    edge = pump_charge_edge(np.asarray(t, float), *sc_params)
    for n in range(rM.shape[0]):
        rM[n] = np.roll(rM[n], int(edge_ref - edge[n]))
    return rM


def correct_pump_charge(M, edge):
    """Shift each delay row by int(edge[0] - edge[n]) columns (notebook, np.roll wraps)."""
    rM = M.copy()
    for n in range(M.shape[0]):
        rM[n, :] = np.roll(M[n, :], int(edge[0] - edge[n]))
    return rM


# ---------------------------------------------------------------------------
# Fit models (same formulas as the notebook)
# ---------------------------------------------------------------------------

def _gated_exp(dt, sig, tau):
    """0.5*(1+erf((dt/sig - sig/tau)/sqrt2)) * exp(-dt/tau), without overflow at large negative dt."""
    dt = np.asarray(dt, dtype=float)
    a = sig / tau
    b = dt / sig
    u = (a - b) / np.sqrt(2)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        far = 0.5 * erfcx(np.maximum(u, 0)) * np.exp(-(a ** 2 + b ** 2) / 2)
        near = 0.5 * erfc(u) * np.exp(-dt / tau)
    return np.where(u > 0, far, near)


def _step(dt, sig):
    return 0.5 * (1 + erf(np.asarray(dt, dtype=float) / sig / np.sqrt(2)))


def one_exp_decay(t, t0, sig, t1, A1, B):
    """Single exponential decay back to baseline (no step)."""
    dt = t - t0
    return A1 * _gated_exp(dt, sig, t1) + B


def one_exp(t, t0, sig, t1, A1, A3, B):
    """Notebook one_exp: decay + step (the notebook calls the step amplitude A2)."""
    dt = t - t0
    return A1 * _gated_exp(dt, sig, t1) + A3 * _step(dt, sig) + B


def two_exp(t, t0, sig, t1, t2, A1, A2, A3, B):
    dt = t - t0
    return A1 * _gated_exp(dt, sig, t1) + A2 * _gated_exp(dt, sig, t2) + A3 * _step(dt, sig) + B


def two_exp1(t, t0, sig, t1, t2, A1, A2, B):
    """Notebook two_exp1: two decays, no step."""
    dt = t - t0
    return A1 * _gated_exp(dt, sig, t1) + A2 * _gated_exp(dt, sig, t2) + B


FIT_MODELS = {
    "one_exp_decay": {"func": one_exp_decay, "params": ["t0", "sig", "t1", "A1", "B"]},
    "one_exp": {"func": one_exp, "params": ["t0", "sig", "t1", "A1", "A3", "B"]},
    "two_exp": {"func": two_exp, "params": ["t0", "sig", "t1", "t2", "A1", "A2", "A3", "B"]},
    "two_exp1": {"func": two_exp1, "params": ["t0", "sig", "t1", "t2", "A1", "A2", "B"]},
}
TIME_PARAMS = ("t0", "sig", "t1", "t2")


def _dynamics_guess(t, S):
    """Starting values read off the data: baseline, signed amplitude, t0, rise and decay."""
    order = np.argsort(t)
    ts, Ss = t[order], S[order]
    n = ts.size
    span = max(float(ts[-1] - ts[0]), 1.0)
    nb = max(3, n // 10)
    B = float(np.median(Ss[:nb]))
    dev = Ss - B
    if n >= 7:
        sm = np.convolve(dev, np.ones(3) / 3, mode="same")
        sm[0], sm[-1] = dev[0], dev[-1]
    else:
        sm = dev.copy()
    k = int(np.argmax(np.abs(sm)))
    A = float(sm[k]) if sm[k] != 0 else 1.0
    rel = sm / A

    def first_above(level):
        idx = np.where(rel > level)[0]
        return int(idx[0]) if idx.size else None

    dstep = float(np.median(np.diff(ts))) if n > 1 else 1.0
    i20, i50, i80 = first_above(0.2), first_above(0.5), first_above(0.8)
    t0 = float(ts[i50]) if i50 is not None else float(ts[k])
    if i20 is not None and i80 is not None and i80 > i20:
        sig = (ts[i80] - ts[i20]) / 1.68  # 20-80 % of an erf step = 1.68 sigma
    else:
        sig = 2 * dstep
    sig = float(np.clip(sig, max(dstep / 2, 1.0), span / 4))
    after = np.where(rel[k:] < np.exp(-1))[0]
    t1 = float(ts[k + after[0]] - ts[k]) if after.size else span
    t1 = float(np.clip(t1, max(dstep, 1.0), 10 * span))
    f = float(np.clip(np.median(dev[-nb:]) / A, 0.0, 1.0))  # fraction left at the longest delays
    return dict(t0=t0, sig=sig, t1=t1, A=A, B=B, f=f, span=span, tmin=float(ts[0]), tmax=float(ts[-1]))


def dynamics_p0_bounds(t, S, model_name):
    g = _dynamics_guess(np.asarray(t, float), np.asarray(S, float))
    A, f, t1 = g["A"], g["f"], g["t1"]
    if model_name == "one_exp_decay":
        p0 = [g["t0"], g["sig"], t1, A, g["B"]]
    elif model_name == "one_exp":
        p0 = [g["t0"], g["sig"], t1, A * (1 - f), A * f, g["B"]]
    elif model_name == "two_exp":
        p0 = [g["t0"], g["sig"], 0.3 * t1, 3 * t1, 0.6 * A * (1 - f), 0.4 * A * (1 - f), A * f, g["B"]]
    elif model_name == "two_exp1":
        p0 = [g["t0"], g["sig"], 0.3 * t1, 3 * t1, A * max(1 - f, 0.3), A * max(f, 0.3), g["B"]]
    else:
        raise ValueError(f"Unknown model {model_name}")
    span = g["span"]
    lb, ub = [], []
    for name in FIT_MODELS[model_name]["params"]:
        if name == "t0":
            lb.append(g["tmin"] - 0.25 * span); ub.append(g["tmax"] + 0.25 * span)
        elif name == "sig":
            lb.append(0.1); ub.append(span)
        elif name in ("t1", "t2"):
            lb.append(1.0); ub.append(100 * span)
        else:  # amplitudes and baseline: either sign
            lb.append(-np.inf); ub.append(np.inf)
    p0 = [float(np.clip(v, lo + 1e-6 * (abs(lo) + 1) if np.isfinite(lo) else v,
                        hi - 1e-6 * (abs(hi) + 1) if np.isfinite(hi) else v))
          for v, lo, hi in zip(p0, lb, ub)]
    return p0, (lb, ub)


def fit_dynamics(t, S, model_name):
    """Fit S(t) with one of FIT_MODELS. Starting values come from the data."""
    model = FIT_MODELS[model_name]
    t = np.asarray(t, dtype=float)
    S = np.asarray(S, dtype=float)
    ok = np.isfinite(t) & np.isfinite(S)
    p0, bounds = dynamics_p0_bounds(t[ok], S[ok], model_name)
    npar = len(p0)
    out = dict(p=np.asarray(p0, float), perr=np.full(npar, np.nan), pcov=None,
               success=False, message="", p0=np.asarray(p0, float))
    if ok.sum() <= npar:
        out["message"] = f"only {int(ok.sum())} delay points for {npar} parameters"
        return out
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            p, pcov = curve_fit(model["func"], t[ok], S[ok], p0=p0, bounds=bounds,
                                method="trf", x_scale="jac", maxfev=20000)
        perr = np.sqrt(np.abs(np.diag(pcov))) if pcov is not None else np.full(npar, np.nan)
        if model_name in ("two_exp", "two_exp1") and p[2] > p[3]:
            # keep t1 the fast component
            idx = list(range(npar))
            idx[2], idx[3], idx[4], idx[5] = 3, 2, 5, 4
            p, perr = p[idx], perr[idx]
            pcov = pcov[np.ix_(idx, idx)] if pcov is not None else None
        out.update(p=p, perr=perr, pcov=pcov, success=True, message="converged")
    except Exception as e:
        out["message"] = str(e)
        logger.warning(f"Dynamics fit failed: {e}")
    return out


def format_fit_params(model_name, p, perr):
    names = FIT_MODELS[model_name]["params"]
    lines = []
    for name, v, e in zip(names, p, perr):
        unit = " fs" if name in TIME_PARAMS else ""
        lines.append(f"{name} = {v:.4g} ± {e:.2g}{unit}")
    return lines


class AnalysisWorker(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal(dict)

    def __init__(self, folder, data, params):
        super().__init__()
        self.folder = folder
        self.data = data
        self.params = params

    def run(self):
        try:
            self.finished.emit(self._analyse())
        except Exception as e:
            logger.exception("AnalysisWorker failed")
            self.finished.emit({"error": str(e)})

    def _analyse(self):
        P = self.params
        AVG = np.asarray(self.data["analog"])
        CNT = np.asarray(self.data["counting"])
        TOF = np.asarray(self.data["tof"], dtype=float)
        n_files = AVG.shape[0]
        n_start = max(0, int(P.get("n_start", 0)))
        n_stop = min(n_files, int(P.get("n_stop", n_files)))
        if n_stop <= n_start:
            raise ValueError(f"Stop file index ({n_stop}) must be larger than start ({n_start}); "
                             f"{n_files} files are loaded.")
        model_name = P.get("model", "two_exp")
        if model_name not in FIT_MODELS:
            raise ValueError(f"Unknown fit model '{model_name}'")
        notes = []
        if P.get("baseline_note"):
            notes.append(P["baseline_note"])
        logger.info("=== ANALYSIS STARTED ===")
        self.progress.emit(5)

        # --- 1. delays (log.dat) and folding of the round trips ------------
        LOG = read_log(self.folder)
        l0 = float(P.get("l0_mm", GLOBAL_SETTINGS["fit"].get("t0_fixed_mm", 142.378)))
        directions = P.get("directions", "both")
        off = int(self.data.get("first_file_number", 0))
        layout, sel, counts, n_sweeps, labtime, layout_info = None, None, None, None, None, []
        if LOG is None:
            t_fs = np.arange(n_stop - n_start, dtype=float)
            t_unit = "file"
            scan_ids = []
            fAVG = AVG[n_start:n_stop].astype(float)
            fCNT = CNT[n_start:n_stop].astype(float)
            notes.append("log.dat not found: no folding, delay axis = file number")
        else:
            t_unit = "fs"
            labtime = LOG[:, 1] - LOG[0, 1]
            layout = scan_layout(LOG, off, n_files, l0)
            layout_info = describe_layout(layout)
            if layout["n_valid"] < n_files:
                k = n_files - layout["n_valid"]
                notes.append(f"{k} file{'s have' if k != 1 else ' has'} no line in log.dat yet and "
                             f"{'are' if k != 1 else 'is'} not used")
            scan_ids, sel, scan_notes = select_files(layout, n_start, n_stop, P.get("scans", "all"), directions)
            notes += scan_notes
            t_fs, fAVG, counts, n_sweeps = fold_by_position(AVG, layout, sel)
            _, fCNT, _, _ = fold_by_position(CNT, layout, sel)
            logger.info(f"Folded scans {scan_ids} ({directions}): {t_fs.size} delays from {n_sweeps} sweeps")
        Npts = t_fs.size
        self.progress.emit(30)

        # --- 2. space-charge correction -----------------------------------
        c0, c1 = tof_window(TOF, P.get("edge_tof_min", 360), P.get("edge_tof_max", 395))
        level = float(P.get("edge_level", 35))
        sc_applied = bool(P.get("sc_correction", True))
        edge_fit = edge_raw = sc_params = None
        sc_ok = None
        if sc_applied:
            edge_fit, edge_raw, sc_params, sc_ok = find_pump_charge(t_fs, fCNT[:, c0:c1], level)
            if not sc_ok:
                notes.append("space-charge edge fit failed: no correction applied")
            rfCNT = correct_pump_charge(fCNT, edge_fit)
            rfAVG = correct_pump_charge(fAVG, edge_fit)
        else:
            rfCNT = fCNT.copy()
            rfAVG = fAVG.copy()

        # forward and backward sweeps folded on their own, same correction, same scale:
        # if the fold is right, their dynamics lie on top of each other
        sweeps = {}
        if layout is not None and directions == "both":
            use_sc = sc_applied and sc_ok
            for name, dmask in (("forward", sel & layout["forward"]), ("backward", sel & ~layout["forward"])):
                if dmask.any():
                    td, Fd, _, nd = fold_by_position(CNT, layout, dmask)
                    Rd = shift_rows(Fd, td, edge_fit[0] if use_sc else 0.0, sc_params if use_sc else None)
                    sweeps[name] = {"t": td, "rfCNT": Rd * (n_sweeps / nd), "n_sweeps": nd}
        self.progress.emit(55)

        # --- 3. dynamics in the fit window --------------------------------
        s1, s2 = tof_window(TOF, P.get("fit_tof_min", 370), P.get("fit_tof_max", 400))
        S = np.sum(rfCNT[:, s1:s2], axis=1)
        fit = fit_dynamics(t_fs, S, model_name)
        if not fit["success"]:
            notes.append(f"fit did not converge ({fit['message']}); the curve shown is the starting guess")
        self.progress.emit(80)

        # --- 4. FFT over lab time (raw, unfolded files) -------------------
        fft_result = None
        if P.get("fft", True):
            channel = P.get("fft_channel", "AVG")
            M = AVG if channel == "AVG" else CNT
            a = max(0, min(int(P.get("fft_file_start", 0)), n_files - 1))
            b = max(a + 2, min(int(P.get("fft_file_end", n_files)), n_files))
            b = min(b, n_files)
            f1, f2 = tof_window(TOF, P.get("fft_tof_min", 100), P.get("fft_tof_max", 500))
            series = np.sum(M[a:b, f1:f2], axis=1)
            spec = np.fft.fft(series - np.mean(series))
            dt = None
            if labtime is not None and labtime.size >= off + b and b - a > 1:
                dt = float(np.mean(np.diff(labtime[off + a:off + b])))
            fft_result = {"freq_bins": np.arange(series.size), "power": np.abs(spec), "N": int(series.size),
                          "dt": dt, "channel": channel, "files": (a, b)}
        self.progress.emit(95)

        return {
            "fAVG": fAVG, "fCNT": fCNT, "rfAVG": rfAVG, "rfCNT": rfCNT,
            "edge_raw": edge_raw, "edge_fit": edge_fit, "sc_params": sc_params,
            "sc_ok": sc_ok, "sc_applied": sc_applied, "edge_window": (c0, c1), "edge_level": level,
            "fit_window": (s1, s2), "S": S,
            "p": fit["p"], "perr": fit["perr"], "pcov": fit["pcov"], "p0": fit["p0"],
            "fit_success": fit["success"], "fit_message": fit["message"],
            "t_fs": t_fs, "t_unit": t_unit, "fft": fft_result, "model_name": model_name,
            "Npts": int(Npts), "scan_ids": scan_ids, "n_start": n_start, "n_stop": n_stop,
            "notes": notes, "directions": directions, "counts": counts, "n_sweeps": n_sweeps,
            "sweeps": sweeps, "layout_info": layout_info,
        }



# ============================================================================
# Pop-up input dialogs: every number the user has to choose is asked here,
# with an explanation of what it does and, where useful, a live preview.
# ============================================================================

MODEL_HELP = {
    "one_exp_decay": "A1·G(t1) + B: one decay back to the baseline.",
    "one_exp": "A1·G(t1) + A3·step + B: one decay plus a long-lived step.",
    "two_exp": "A1·G(t1) + A2·G(t2) + A3·step + B: fast and slow decay plus a step.",
    "two_exp1": "A1·G(t1) + A2·G(t2) + B: fast and slow decay, no step (the notebook's MODEL).",
}
MODEL_INTRO = ("G(τ) is an exponential decay starting at t0, convolved with a Gaussian of width sig "
               "(the cross-correlation); 'step' is a Gaussian-smoothed step at t0; B is the signal before t0.")

_HELP_CSS = "color:#555; font-size:11px;"
_INFO_CSS = "QLabel { background:#f4f6f8; border:1px solid #d5dbe1; padding:6px; }"


class FieldForm(QWidget):
    """Labelled input fields, each followed by a one-line explanation."""
    changed = pyqtSignal()

    def __init__(self, fields, parent=None):
        super().__init__(parent)
        self.widgets, self.kinds, self._suggest = {}, {}, {}
        grid = QGridLayout(self)
        grid.setColumnStretch(1, 1)
        row = 0
        for f in fields:
            key, kind = f["key"], f.get("kind", "float")
            if kind == "float":
                w = QDoubleSpinBox()
                w.setRange(f.get("min", -1e12), f.get("max", 1e12))
                w.setDecimals(f.get("decimals", 2))
                w.setSingleStep(f.get("step", 1.0))
                w.setValue(_safe_float(f.get("value", 0.0)))
                if f.get("suffix"):
                    w.setSuffix(" " + f["suffix"])
                w.valueChanged.connect(lambda *_: self.changed.emit())
            elif kind == "int":
                w = QSpinBox()
                w.setRange(int(f.get("min", 0)), int(f.get("max", 10**9)))
                w.setValue(int(f.get("value", 0)))
                if f.get("suffix"):
                    w.setSuffix(" " + f["suffix"])
                w.valueChanged.connect(lambda *_: self.changed.emit())
            elif kind == "text":
                w = QLineEdit(str(f.get("value", "")))
                w.textChanged.connect(lambda *_: self.changed.emit())
            elif kind == "sci":
                # per-shot data can be ~1e-5: a plain box with scientific notation instead of a spin box
                w = QLineEdit(f"{_safe_float(f.get('value', 0.0)):.6g}")
                val = QDoubleValidator()
                val.setNotation(QDoubleValidator.ScientificNotation)
                w.setValidator(val)
                w.textChanged.connect(lambda *_: self.changed.emit())
            elif kind == "choice":
                w = QComboBox()
                w.addItems(list(f["choices"]))
                w.setCurrentText(str(f.get("value", "")))
                w.currentTextChanged.connect(lambda *_: self.changed.emit())
            elif kind == "bool":
                w = QCheckBox(f["label"])
                w.setChecked(bool(f.get("value", False)))
                w.stateChanged.connect(lambda *_: self.changed.emit())
            else:
                raise ValueError(f"unknown field kind {kind}")
            self.widgets[key] = w
            self.kinds[key] = kind
            if kind == "bool":
                grid.addWidget(w, row, 0, 1, 3)
            else:
                grid.addWidget(QLabel(f["label"]), row, 0)
                grid.addWidget(w, row, 1)
            if f.get("suggest"):
                b = QPushButton("Use suggestion")
                b.setEnabled(False)
                b.clicked.connect(lambda _=False, k=key: self._use_suggestion(k))
                grid.addWidget(b, row, 2)
                self._suggest[key] = [b, None]
            row += 1
            if f.get("help"):
                h = QLabel(f["help"])
                h.setWordWrap(True)
                h.setTextFormat(Qt.RichText)
                h.setStyleSheet(_HELP_CSS)
                grid.addWidget(h, row, 0, 1, 3)
                row += 1

    def value(self, key):
        w, kind = self.widgets[key], self.kinds[key]
        if kind in ("float", "int"):
            return w.value()
        if kind == "sci":
            return _safe_float(w.text().replace(",", "."), 0.0)
        if kind == "text":
            return w.text()
        if kind == "choice":
            return w.currentText()
        return w.isChecked()

    def values(self):
        return {k: self.value(k) for k in self.widgets}

    def set_value(self, key, v):
        w, kind = self.widgets[key], self.kinds[key]
        if kind == "float":
            w.setValue(float(v))
        elif kind == "int":
            w.setValue(int(v))
        elif kind == "text":
            w.setText(str(v))
        elif kind == "sci":
            w.setText(f"{float(v):.6g}")
        elif kind == "choice":
            w.setCurrentText(str(v))
        else:
            w.setChecked(bool(v))

    def set_suggestion(self, key, v, text=None):
        b = self._suggest[key][0]
        self._suggest[key][1] = v
        b.setEnabled(v is not None)
        b.setText(text or ("Use suggestion" if v is None else f"Use {v:.4g}"))

    def _use_suggestion(self, key):
        v = self._suggest[key][1]
        if v is not None:
            self.set_value(key, v)


class FormBody(QWidget):
    """Explanation + fields + info box + optional preview plot."""

    def __init__(self, intro, fields, preview=False, on_change=None, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lab = QLabel(intro)
        lab.setWordWrap(True)
        lab.setTextFormat(Qt.RichText)
        lay.addWidget(lab)
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        lay.addWidget(line)
        self.form = FieldForm(fields)
        lay.addWidget(self.form)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.RichText)
        self.info.setStyleSheet(_INFO_CSS)
        self.info.setVisible(False)
        lay.addWidget(self.info)
        self.canvas = None
        if preview:
            self.figure = Figure(figsize=(6, 2.6), dpi=100, layout="constrained")
            self.canvas = FigureCanvas(self.figure)
            self.canvas.setMinimumHeight(220)
            self.ax = self.figure.add_subplot(111)
            lay.addWidget(self.canvas)
        lay.addStretch()
        self.on_change = on_change
        self.form.changed.connect(self.refresh)

    def refresh(self):
        if self.on_change is None:
            return
        try:
            self.on_change(self)
        except Exception as e:
            logger.exception("Dialog preview failed")
            self.set_info(f"<span style='color:#a00'>Cannot evaluate these settings: {e}</span>")

    def set_info(self, html):
        self.info.setText(html)
        self.info.setVisible(bool(html))

    def draw(self):
        if self.canvas is not None:
            self.canvas.draw_idle()


def _scrolled(widget):
    sc = QScrollArea()
    sc.setWidget(widget)
    sc.setWidgetResizable(True)
    sc.setFrameShape(QFrame.NoFrame)
    return sc


class FormDialog(QDialog):
    """Modal pop-up asking for a few numbers, with explanations."""

    def __init__(self, parent, title, intro, fields, preview=False, on_change=None, validate=None, ok_text="OK"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(620)
        self._validate = validate
        lay = QVBoxLayout(self)
        self.body = FormBody(intro, fields, preview, on_change)
        lay.addWidget(_scrolled(self.body))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(ok_text)
        buttons.accepted.connect(self._try_accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.body.refresh()

    def _try_accept(self):
        msg = self._validate(self.body) if self._validate else None
        if msg:
            QMessageBox.warning(self, self.windowTitle(), msg)
            return
        self.accept()

    def values(self):
        return self.body.form.values()


class FormPage(QWizardPage):
    def __init__(self, title, intro, fields, preview=False, on_change=None, validate=None):
        super().__init__()
        self.setTitle(title)
        lay = QVBoxLayout(self)
        self.body = FormBody(intro, fields, preview, on_change)
        lay.addWidget(_scrolled(self.body))
        self._validate = validate

    def initializePage(self):
        self.body.refresh()

    def validatePage(self):
        msg = self._validate(self.body) if self._validate else None
        if msg:
            QMessageBox.warning(self, self.title(), msg)
            return False
        return True

    def values(self):
        return self.body.form.values()


def tof_preview_window(TOF, lo, hi, pad=25.0):
    return tof_window(TOF, min(lo, hi) - pad, max(lo, hi) + pad)


def draw_dynamics_preview(body, TOF, t_fs, M, label):
    """Pump-probe difference spectrum (later minus earliest delays) with the dynamics window shaded."""
    v = body.form.values()
    s1, s2 = tof_window(TOF, v["fit_tof_min"], v["fit_tof_max"])
    p1, p2 = tof_preview_window(TOF, v["fit_tof_min"], v["fit_tof_max"], pad=40.0)
    t = np.asarray(t_fs, float)
    early = t <= np.percentile(t, 15)
    if early.all() or not early.any():
        early = np.arange(t.size) < max(1, t.size // 7)
    diff = M[~early].mean(axis=0) - M[early].mean(axis=0)
    S = M[:, s1:s2].sum(axis=1)
    ax = body.ax
    ax.clear()
    ax.plot(TOF[p1:p2], diff[p1:p2], "k-", lw=1)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.axvspan(TOF[s1], TOF[s2 - 1], color="tab:orange", alpha=0.25, label="dynamics window")
    ax.set_xlabel("TOF (ns)")
    ax.set_ylabel("later − earliest delays")
    ax.set_title(f"Pump-induced change ({label})", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    body.draw()
    body.set_info(
        f"Window {TOF[s1]:.1f}–{TOF[s2 - 1]:.1f} ns = {s2 - s1} samples. "
        f"Summed counts per delay: {S.min():.4g} to {S.max():.4g}.<br>"
        f"<b>{v['model']}</b>: {MODEL_HELP[v['model']]}<br><span style='{_HELP_CSS}'>{MODEL_INTRO}</span>")


def dynamics_fields(fit_min, fit_max, model):
    return [
        dict(key="fit_tof_min", label="Window start", suffix="ns", value=fit_min, min=0, max=1e6, decimals=1,
             help="The dynamics S(t) is the sum of the corrected CNT over this TOF window, for each delay "
                  "(notebook: S = sum(rfCNT[:, si1:si2], axis=1)). Choose it where the pump-induced change "
                  "in the plot below is large. A sum over a window needs no Jacobian: the same electrons "
                  "are counted whether the window is given in TOF or in energy."),
        dict(key="fit_tof_max", label="Window end", suffix="ns", value=fit_max, min=0, max=1e6, decimals=1),
        dict(key="model", kind="choice", label="Fit model", value=model, choices=list(FIT_MODELS),
             help="Starting values are read off the data (baseline, amplitude and its sign, t0, rise and decay "
                  "times), so no numbers have to be guessed."),
    ]


def make_refit_dialog(parent, TOF, t_fs, rfCNT, fit_min, fit_max, model):
    intro = ("<b>Refit the dynamics</b><br>Choose the TOF window to sum and the model to fit. "
             "The space-charge correction and the folding are kept from the last run.")
    return FormDialog(parent, "Refit dynamics", intro, dynamics_fields(fit_min, fit_max, model), preview=True,
                      on_change=lambda b: draw_dynamics_preview(b, TOF, t_fs, rfCNT, "corrected data"),
                      validate=lambda b: None if b.form.value("fit_tof_max") > b.form.value("fit_tof_min")
                      else "The window end must be larger than its start.",
                      ok_text="Fit")


class AnalysisWizard(QWizard):
    """Asks for every analysis setting in turn, explaining each step of the notebook."""

    def __init__(self, parent, folder, data, defaults):
        super().__init__(parent)
        self.setWindowTitle("Analysis set-up")
        self.setWizardStyle(QWizard.ClassicStyle)
        self.setMinimumSize(760, 700)
        self.setButtonText(QWizard.FinishButton, "Run analysis")
        self.folder = folder
        self.data = data          # all three chopper data sets
        self.TOF = np.asarray(data["tof"], float)
        self.n_files = n_files_of(data)
        self.LOG = read_log(folder)
        self._fold_cache = {}
        d = defaults

        # ---- 0. which data set
        p0_intro = (
            "<b>Step 1 of 5 – data</b><br>Every step of a chopper scan holds three data sets, all per shot: "
            "<b>pump-probe</b> (pump on) and <b>baseline</b> (pump off) from TOF_n.dat, and <b>baseline "
            "subtracted</b> (on − off) from XUV_n.dat. The analysis (folding, space-charge correction, dynamics "
            "and FFT) runs on the data set chosen here.")
        self.p0 = FormPage("Data to analyse", p0_intro, [
            dict(key="dataset", kind="choice", label="Analyse", value=SET_LABELS.get(d.get("dataset", "sub")),
                 choices=[SET_LABELS["tot"], SET_LABELS["sub"]],
                 help="<b>Pump-probe</b>: the whole spectrum with the pump on, as in the non-chopper analysis. "
                      "<b>Baseline subtracted</b>: only what the pump changes, so small pump-induced signals stand "
                      "out against the probe-only background; the space-charge 'edge' is then an edge of the "
                      "difference spectrum."),
        ], preview=True, on_change=self._p0_change)

        # ---- 1. delays and scans
        p1_intro = (
            "<b>Step 2 of 5 – delays and scans</b><br>"
            "A <b>scan</b> is one round trip of the delay stage: a forward sweep and the way back, e.g. 300 "
            "steps. log.dat holds one line per file (TOF_n = line n): the step counter, which restarts with "
            "every scan, the lab time and the measured stage position l. Each scan is <b>folded on itself</b>: "
            "every file is put at its measured delay t = 2·(l − l0)/c and averaged with the files at the same "
            "stage position, from both sweeps and all selected scans. This works whatever the turning point "
            "and the backlash do, unlike reversing the second half by file number.")
        self.p1 = FormPage("Delays and scans", p1_intro, [
            dict(key="l0_mm", label="Time zero l0", suffix="mm", value=d["l0_mm"], min=-1000, max=1000,
                 decimals=4, step=0.001,
                 help="Stage position at zero delay. 1 µm of stage moves the delay by 6.67 fs. "
                      "After a fit, the summary suggests a corrected l0 = l0 + c·t0/2."),
            dict(key="n_start", kind="int", label="First file", value=d["n_start"], min=0, max=10**7,
                 help="Files before it are ignored (e.g. a warm-up period)."),
            dict(key="n_stop", kind="int", label="Last file (excluded)", value=min(d["n_stop"], self.n_files),
                 min=1, max=10**7, help="Only scans that lie completely between these two files are used, "
                                         "unless you list an unfinished scan explicitly."),
            dict(key="scans", kind="text", label="Scans", value=d["scans"],
                 help="'all', or a list of round trips, e.g. 1-3,5. Scan 1 is the first round trip in "
                      "log.dat (forward and back)."),
            dict(key="directions", kind="choice", label="Sweeps", value=d.get("directions", "both"),
                 choices=list(DIRECTIONS),
                 help="'both' for the analysis. 'forward only' or 'backward only' to check one direction: "
                      "after a run, the dynamics plot also shows both directions separately."),
        ], preview=True, on_change=self._p1_change, validate=self._p1_validate)

        # ---- 2. space charge
        p2_intro = (
            "<b>Step 3 of 5 – space-charge correction</b><br>"
            "The pump's space charge shifts the whole spectrum in TOF near and after time zero. For each delay "
            "the edge is the column where the folded CNT is closest to the level, inside the TOF window. "
            "a·τ/(b+τ)+c is fitted to these edges, and each delay row is shifted back by the fitted edge "
            "(notebook: find_pump_charge and correct_pump_charge).")
        self.p2 = FormPage("Space-charge correction", p2_intro, [
            dict(key="sc_correction", kind="bool", label="Apply the space-charge correction",
                 value=d["sc_correction"]),
            dict(key="edge_tof_min", label="Edge window start", suffix="ns", value=d["edge_tof_min"],
                 min=0, max=1e6, decimals=1,
                 help="Pick a window around a sharp edge of the spectrum that the pump moves."),
            dict(key="edge_tof_max", label="Edge window end", suffix="ns", value=d["edge_tof_max"],
                 min=0, max=1e6, decimals=1),
            dict(key="edge_level", kind="sci", label="Level", value=d["edge_level"], suggest=True,
                 help="Must lie on the slope of the edge, between the counts before and after it (the red line "
                      "in the plot). It scales with the number of scans summed, so it changes when you fold a "
                      "different number of scans. The suggestion is halfway between the 5th and 95th "
                      "percentile in the window."),
        ], preview=True, on_change=self._p2_change, validate=self._p2_validate)

        # ---- 3. dynamics
        p3_intro = ("<b>Step 4 of 5 – dynamics</b><br>The counts in a TOF window are summed for each delay and "
                    "fitted with a rise-and-decay model.")
        self.p3 = FormPage("Dynamics window and model", p3_intro,
                           dynamics_fields(d["fit_tof_min"], d["fit_tof_max"], d["model"]),
                           preview=True, on_change=self._p3_change,
                           validate=lambda b: None if b.form.value("fit_tof_max") > b.form.value("fit_tof_min")
                           else "The window end must be larger than its start.")

        # ---- 4. FFT
        p4_intro = ("<b>Step 5 of 5 – drifts in lab time (FFT)</b><br>For each raw file (not folded) the signal "
                    "in a TOF window is summed, and the Fourier transform over the file number shows periodic "
                    "drifts of the source or the pump (notebook: Fourier analysis).")
        self.p4 = FormPage("FFT over lab time", p4_intro, [
            dict(key="fft", kind="bool", label="Compute the FFT", value=d["fft"]),
            dict(key="fft_channel", kind="choice", label="Channel", value=d["fft_channel"], choices=["AVG", "CNT"],
                 help="AVG (analog average) as in the notebook, or CNT (counting)."),
            dict(key="fft_file_start", kind="int", label="First file", value=d["fft_file_start"], min=0, max=10**7),
            dict(key="fft_file_end", kind="int", label="Last file (excluded)",
                 value=min(d["fft_file_end"], self.n_files), min=1, max=10**7),
            dict(key="fft_tof_min", label="TOF window start", suffix="ns", value=d["fft_tof_min"], min=0,
                 max=1e6, decimals=1),
            dict(key="fft_tof_max", label="TOF window end", suffix="ns", value=d["fft_tof_max"], min=0,
                 max=1e6, decimals=1),
        ], on_change=self._p4_change,
            validate=lambda b: None if b.form.value("fft_file_end") - b.form.value("fft_file_start") >= 3
            else "The FFT needs at least 3 files.")

        for p in (self.p0, self.p1, self.p2, self.p3, self.p4):
            self.addPage(p)

    # ---- helpers
    def _layout(self):
        """Scan structure for the current l0 (None without log.dat)."""
        if self.LOG is None:
            return None
        l0 = round(self.p1.body.form.value("l0_mm"), 6)
        key = ("layout", l0)
        if key not in self._fold_cache:
            self._fold_cache[key] = scan_layout(self.LOG, self.data.get("first_file_number", 0), self.n_files, l0)
        return self._fold_cache[key]

    def dataset(self):
        label = self.p0.body.form.value("dataset")
        return next(k for k, v in SET_LABELS.items() if v == label)

    def _view(self):
        return data_view(self.data, self.dataset(), for_analysis=True)

    def _folded(self):
        """(t_fs, folded CNT, scan_ids) for the step-1 choices; cached."""
        v = self.p1.values()
        key = (self.dataset(), v["n_start"], v["n_stop"], v["scans"].strip(), v["directions"], round(v["l0_mm"], 6))
        if key not in self._fold_cache:
            CNT = np.asarray(self._view()["counting"])
            layout = self._layout()
            if layout is None:
                a, b = max(0, v["n_start"]), min(self.n_files, v["n_stop"])
                if b <= a:
                    raise ValueError("The last file must come after the first.")
                self._fold_cache[key] = (np.arange(b - a, dtype=float), CNT[a:b].astype(float), [])
            else:
                ids, sel, _ = select_files(layout, v["n_start"], v["n_stop"], v["scans"], v["directions"])
                t, F, _, _ = fold_by_position(CNT, layout, sel)
                self._fold_cache[key] = (t, F, ids)
        return self._fold_cache[key]

    # ---- step 0
    def _p0_change(self, body):
        ds = self.dataset()
        lo = min(self.p2.body.form.value("edge_tof_min"), self.p3.body.form.value("fit_tof_min")) - 60
        hi = max(self.p2.body.form.value("edge_tof_max"), self.p3.body.form.value("fit_tof_max")) + 60
        i1, i2 = tof_window(self.TOF, lo, hi)
        ch = "counting" if self.data.get("has_counting", True) else "analog"
        sign = 1.0 if ch == "counting" else -1.0
        x = self.TOF[i1:i2]
        ax = body.ax
        ax.clear()
        for sk, col in (("tot", "tab:green"), ("base", "tab:gray")):
            ax.plot(x, sign * self.data["sets"][sk][ch][:, i1:i2].mean(axis=0), color=col, lw=1,
                    label=SET_LABELS[sk] + (" ← analysed" if sk == ds else ""))
        ax.set_xlabel("TOF (ns)")
        ax.set_ylabel(("CNT" if ch == "counting" else "−AVG") + " per shot")
        ax2 = body.figure.axes[1] if len(body.figure.axes) > 1 else ax.twinx()
        ax2.clear()
        ax2.plot(x, sign * self.data["sets"]["sub"][ch][:, i1:i2].mean(axis=0), color="tab:red", lw=1,
                 label=SET_LABELS["sub"] + (" ← analysed" if ds == "sub" else ""))
        ax2.axhline(0, color="tab:red", lw=0.5, ls=":")
        ax2.set_ylabel("on − off", color="tab:red")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
        ax.set_title("Mean over all files", fontsize=9)
        body.draw()
        lines = []
        n_on, n_off = np.asarray(self.data.get("n_on", [])), np.asarray(self.data.get("n_off", []))
        if n_on.size and np.isfinite(n_on).any():
            lines.append(f"Shots per file: pump on {np.nanmedian(n_on):.0f}, pump off {np.nanmedian(n_off):.0f} "
                         f"(median over files).")
        if not self.data.get("has_counting", True):
            lines.append("These files have no counting columns (averaging mode): the analysis uses −AVG "
                         "wherever the notebook uses CNT.")
        if not self.data.get("sub_from_xuv", True):
            lines.append("Some XUV files are missing: their on − off data were computed from the TOF file.")
        body.set_info("<br>".join(lines))

    # ---- step 1
    def _p1_change(self, body):
        v = body.form.values()
        lines = [f"{self.n_files} files loaded."]
        layout = self._layout()
        ax = body.ax
        ax.clear()
        if layout is None:
            lines.append("No log.dat in this folder: the files are analysed one by one, without folding, "
                         "and the delay axis is the file number.")
            body.draw()
            body.set_info("<br>".join(lines))
            return
        lines += describe_layout(layout)
        sel = None
        try:
            ids, sel, notes = select_files(layout, v["n_start"], v["n_stop"], v["scans"], v["directions"])
            lines.append(f"<b>Scans to fold: {_compact_ids(ids)}</b> ({int(sel.sum())} files, {v['directions']}).")
            lines += notes
        except ValueError as e:
            lines.append(f"<span style='color:#a00'>{e}</span>")
        files = np.arange(layout["n_valid"])
        fwd = layout["forward"]
        use = sel if sel is not None else np.zeros(files.size, bool)
        t = layout["t_fs"]
        ax.plot(files[~use], t[~use], ".", color="0.8", ms=2, label="not used")
        ax.plot(files[use & fwd], t[use & fwd], ".", color="tab:blue", ms=3, label="forward")
        ax.plot(files[use & ~fwd], t[use & ~fwd], ".", color="tab:red", ms=3, label="backward")
        for r in layout["all_runs"]:
            first = np.where(layout["run"] == r)[0]
            if first.size:
                ax.axvline(first[0], color="0.6", lw=0.5, ls=":")
        ax.set_xlabel("file number (dotted: start of a scan)")
        ax.set_ylabel("delay (fs)")
        ax.legend(fontsize=7, loc="upper right", markerscale=3)
        body.draw()
        body.set_info("<br>".join(lines))

    def _p1_validate(self, body):
        try:
            parse_scan_set(body.form.value("scans"))
            self._folded()
        except ValueError as e:
            return str(e)
        return None

    # ---- step 2
    def _p2_change(self, body):
        v = body.form.values()
        t_fs, F, _ = self._folded()
        c0, c1 = tof_window(self.TOF, v["edge_tof_min"], v["edge_tof_max"])
        W = F[:, c0:c1]
        lo, hi = np.percentile(W, 5), np.percentile(W, 95)
        body.form.set_suggestion("edge_level", float(f"{0.5 * (lo + hi):.4g}"))
        level = v["edge_level"]
        i_early, i_late = int(np.argmin(t_fs)), int(np.argmax(t_fs))
        edge = np.argmin(np.abs(W - level), axis=1)
        p1, p2 = tof_preview_window(self.TOF, v["edge_tof_min"], v["edge_tof_max"])
        ax = body.ax
        ax.clear()
        ax.plot(self.TOF[p1:p2], F[i_early, p1:p2], "b-", lw=1, label=f"earliest delay ({t_fs[i_early]:.0f})")
        ax.plot(self.TOF[p1:p2], F[i_late, p1:p2], "g-", lw=1, label=f"latest delay ({t_fs[i_late]:.0f})")
        ax.axvspan(self.TOF[c0], self.TOF[c1 - 1], color="0.85", zorder=0, label="edge window")
        ax.axhline(level, color="r", ls="--", lw=1, label="level")
        ax.set_xlabel("TOF (ns)")
        ax.set_ylabel("folded CNT")
        ax.legend(fontsize=7, loc="best")
        body.draw()
        lines = [f"Folded CNT in {self.TOF[c0]:.1f}–{self.TOF[c1 - 1]:.1f} ns: {W.min():.4g} to {W.max():.4g} "
                 f"(5th–95th percentile {lo:.4g}–{hi:.4g})."]
        lines.append(f"With this level the edge sits at {self.TOF[c0 + edge[i_early]]:.1f} ns at the earliest "
                     f"delay and {self.TOF[c0 + edge[i_late]]:.1f} ns at the latest; over all delays it moves by "
                     f"{int(np.ptp(edge))} samples.")
        if not v["sc_correction"]:
            lines.append("<b>Correction off</b>: the folded data are used as they are.")
        elif not (W.min() < level < W.max()):
            lines.append("<span style='color:#a00'>The level is outside the data in this window, so every "
                         "delay would pick the window border.</span>")
        body.set_info("<br>".join(lines))

    def _p2_validate(self, body):
        v = body.form.values()
        if v["edge_tof_max"] <= v["edge_tof_min"]:
            return "The edge window end must be larger than its start."
        if not v["sc_correction"]:
            return None
        _, F, _ = self._folded()
        c0, c1 = tof_window(self.TOF, v["edge_tof_min"], v["edge_tof_max"])
        W = F[:, c0:c1]
        if not (W.min() < v["edge_level"] < W.max()):
            return (f"The level {v['edge_level']:.4g} is outside the folded counts in this window "
                    f"({W.min():.4g} to {W.max():.4g}). Use the suggestion or switch the correction off.")
        return None

    # ---- step 3
    def _p3_change(self, body):
        t_fs, F, _ = self._folded()
        draw_dynamics_preview(body, self.TOF, t_fs, F, "folded data, before the space-charge correction")

    # ---- step 4
    def _p4_change(self, body):
        v = body.form.values()
        a = max(0, min(v["fft_file_start"], self.n_files - 1))
        b = max(a + 1, min(v["fft_file_end"], self.n_files))
        lines = [f"{b - a} files ({a}–{b - 1}) → frequency bins 1 to {(b - a) // 2}."]
        if self.LOG is not None and self.LOG.shape[0] >= b:
            dt = float(np.mean(np.diff(self.LOG[a:b, 1])))
            lines.append(f"Mean time per file from log.dat: {dt:.2f} s, so bin k is a period of "
                         f"{(b - a) * dt:.0f} s / k.")
        if not v["fft"]:
            lines.append("<b>FFT off.</b>")
        body.set_info("<br>".join(lines))

    def params(self):
        p = {}
        for page in (self.p1, self.p2, self.p3, self.p4):
            p.update(page.values())
        p["dataset"] = self.dataset()
        return p


def make_calibration_dialog(parent):
    cal = GLOBAL_SETTINGS["calibration"]
    intro = (
        "<b>Energy calibration</b>, used by the KE and BE axes of the viewer and by the BE map of the "
        "analysis.<br>KE = ½·mₑ·(L / (t − t₀))²  and  BE = hν − KE − W.<br>"
        "On an energy axis the signal per TOF sample must be converted into a signal per eV with the "
        "<b>Jacobian</b> |dt/dE| = (t − t₀)³ / (mₑ·L²), as in the notebook's KE spectrum. Without it, slow "
        "electrons (low KE, high BE) come out far too weak compared with fast ones.")
    fields = [
        dict(key="harmonic", kind="int", label="Harmonic order", value=cal.get("HARMONIC", 0), min=0, max=999,
             help="hν = harmonic × 1239.84 eV·nm / fundamental wavelength. Set 0 to type hν directly."),
        dict(key="fundamental_nm", label="Fundamental wavelength", suffix="nm", value=cal.get("FUNDAMENTAL_NM", 795.0),
             min=100, max=20000, decimals=1, help="Wavelength of the driving laser (e.g. 795 nm)."),
        dict(key="photon_energy", label="Photon energy hν", suffix="eV", value=cal["PHOTON_ENERGY_EV"],
             min=0, max=10000, decimals=3, help="Computed from the two lines above when the harmonic order is > 0."),
        dict(key="tof_offset", label="TOF offset t₀", suffix="ns", value=cal["TOF_OFFSET_NS"], min=-1e4, max=1e4,
             decimals=3, step=0.1,
             help="Reading of the TOF axis at the moment the electrons are created (trigger delay; the "
                  "notebook's TOF_shift). Samples before t₀ get no energy."),
        dict(key="work_function", label="Work function / offset W", suffix="eV", value=cal["WORK_FUNCTION_EV"],
             min=-100, max=100, decimals=3, step=0.05,
             help="Subtracted in BE = hν − KE − W (spectrometer work function, the notebook's E0)."),
        dict(key="flight_m", label="Flight length L", suffix="m", value=cal["FLIGHT_DISTANCE_M"], min=0.001,
             max=100, decimals=4, step=0.001, help="Drift length of the spectrometer (0.768 m from Johan's thesis)."),
        dict(key="jacobian", kind="bool", label="Apply the Jacobian (intensity per eV) on energy axes",
             value=cal.get("JACOBIAN", True)),
    ]

    def on_change(body):
        f = body.form
        H = f.value("harmonic")
        pe = f.widgets["photon_energy"]
        if H > 0:
            pe.blockSignals(True)
            pe.setValue(PhysicalConstants.HC_EV_NM / f.value("fundamental_nm") * H)
            pe.blockSignals(False)
        pe.setEnabled(H == 0)
        f.widgets["fundamental_nm"].setEnabled(H > 0)
        tmp = CalibrationConstants(TOF_OFFSET_NS=f.value("tof_offset"), WORK_FUNCTION_EV=f.value("work_function"),
                                   FLIGHT_DISTANCE_M=f.value("flight_m"), PHOTON_ENERGY_EV=f.value("photon_energy"))
        rows = ["<tr><th>TOF (ns)</th><th>KE (eV)</th><th>BE (eV)</th><th>|dt/dE| (ns/eV)</th></tr>"]
        for t in (250.0, 300.0, 400.0, 600.0, 1000.0):
            ke = float(tof_to_ke(t, tmp))
            be = float(tof_to_binding_energy(t, tmp.PHOTON_ENERGY_EV, tmp))
            jac = float(tof_jacobian(t, tmp))
            rows.append(f"<tr><td align='right'>{t:.0f}</td><td align='right'>{ke:.3f}</td>"
                        f"<td align='right'>{be:.3f}</td><td align='right'>{jac:.2f}</td></tr>")
        body.set_info("With these values:<table cellspacing='6'>" + "".join(rows) + "</table>")

    def validate(body):
        if body.form.value("photon_energy") <= 0:
            return "The photon energy must be positive."
        return None

    return FormDialog(parent, "Energy calibration", intro, fields, on_change=on_change, validate=validate,
                      ok_text="Apply")


def calibration_from_values(v):
    """Store dialog values in the settings (hν recomputed from harmonic and wavelength when H > 0)."""
    cal = GLOBAL_SETTINGS["calibration"]
    H = int(v.get("harmonic", cal.get("HARMONIC", 0)))
    lam = float(v.get("fundamental_nm", cal.get("FUNDAMENTAL_NM", 795.0)))
    hv = PhysicalConstants.HC_EV_NM / lam * H if H > 0 else float(v.get("photon_energy", cal["PHOTON_ENERGY_EV"]))
    cal.update(HARMONIC=H, FUNDAMENTAL_NM=lam, PHOTON_ENERGY_EV=hv,
               TOF_OFFSET_NS=float(v.get("tof_offset", cal["TOF_OFFSET_NS"])),
               WORK_FUNCTION_EV=float(v.get("work_function", cal["WORK_FUNCTION_EV"])),
               FLIGHT_DISTANCE_M=float(v.get("flight_m", cal["FLIGHT_DISTANCE_M"])),
               JACOBIAN=bool(v.get("jacobian", cal.get("JACOBIAN", True))))
    save_settings(GLOBAL_SETTINGS)


def calibration_summary():
    c = CalibrationConstants()
    cal = GLOBAL_SETTINGS["calibration"]
    src = (f"H{cal['HARMONIC']} of {cal['FUNDAMENTAL_NM']:.0f} nm" if int(cal.get("HARMONIC", 0)) > 0 else "typed")
    return (f"hν = {c.PHOTON_ENERGY_EV:.3f} eV ({src})\nt₀ = {c.TOF_OFFSET_NS:.2f} ns, W = {c.WORK_FUNCTION_EV:.2f} eV, "
            f"L = {c.FLIGHT_DISTANCE_M:.3f} m\nJacobian: {'on (per eV)' if c.JACOBIAN else 'off (per TOF sample)'}")

class AnalysisWindow(QMainWindow):
    IMAGE_PLOTS = ["Raw Avg", "Folded", "SC Corrected", "SC Corr BE"]
    LINE_PLOTS = ["FFT", "Dynamics Log", "Dynamics Lin", "Residuals"]
    ALL_PLOTS = IMAGE_PLOTS + LINE_PLOTS

    def __init__(self, folder, data, main_window=None):
        super().__init__()
        self.setWindowTitle(f"Analysis: {os.path.basename(folder)}")
        from PyQt5.QtWidgets import QDesktopWidget
        screen = QDesktopWidget().screenGeometry()
        width = max(int(screen.width() * 0.85), 1200)
        height = max(int(screen.height() * 0.80), 700)
        self.resize(width, height)
        self.folder = folder
        self.data = data
        self.main_window = main_window
        self.TOF = np.asarray(data["tof"], dtype=float)
        self._last_analysis = None
        self._analysis_worker = None
        self._plot_artists = {}
        self._artists_initialized = False
        self._setup_ui()

    # ------------------------------------------------------------------ UI
    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        controls_widget = QWidget()
        controls_widget.setLayout(self._create_controls())
        scroll = QScrollArea()
        scroll.setWidget(controls_widget)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(300)
        main_layout.addWidget(scroll, 1)

        self.figure = Figure(figsize=(12, 10), dpi=100, layout="constrained")
        self.canvas = FigureCanvas(self.figure)
        main_layout.addWidget(self.canvas, 4)

        main_layout.addLayout(self._create_customize_panel(), 1)

    @staticmethod
    def _dspin(lo, hi, val, decimals=1, step=1.0):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setSingleStep(step)
        s.setValue(_safe_float(val))
        return s

    def _create_controls(self):
        v = QVBoxLayout()
        an = GLOBAL_SETTINGS["analysis"]

        grp = QGroupBox("Analysis")
        g = QVBoxLayout()
        intro = QLabel("Run analysis… asks for every setting in turn (delays and scans, space-charge "
                       "correction, dynamics window and model, FFT), explains each one and shows a preview.")
        intro.setWordWrap(True)
        g.addWidget(intro)
        self.btn_run = QPushButton("Run analysis…")
        self.btn_run.clicked.connect(self.run_analysis)
        g.addWidget(self.btn_run)
        self.btn_refit = QPushButton("Refit…")
        self.btn_refit.setToolTip("Change the dynamics window or the model and fit again")
        self.btn_refit.clicked.connect(self.refit_only)
        self.btn_refit.setEnabled(False)
        g.addWidget(self.btn_refit)
        self.btn_rerun = QPushButton("Run again (same settings)")
        self.btn_rerun.setToolTip("Repeats the last analysis without the wizard. If it went up to the newest\n"
                                  "file, it now includes the files that arrived since (live acquisition).")
        self.btn_rerun.clicked.connect(self.rerun)
        self.btn_rerun.setEnabled(False)
        g.addWidget(self.btn_rerun)
        self.btn_export_csv = QPushButton("Export fit to CSV")
        self.btn_export_csv.clicked.connect(self._export_fit_to_csv)
        self.btn_export_csv.setEnabled(False)
        g.addWidget(self.btn_export_csv)
        self.summary = QLabel("No analysis yet.")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.summary.setStyleSheet("QLabel { background:#f4f6f8; border:1px solid #d5dbe1; padding:5px; }")
        g.addWidget(self.summary)
        grp.setLayout(g)
        v.addWidget(grp)

        # ---- display of the maps (view only, no effect on the analysis)
        disp = QGroupBox("Maps (display only)")
        g = QGridLayout()
        self.spin_map_tof_min = self._dspin(0, 1e6, an.get("map_tof_min_ns", 200.0))
        self.spin_map_tof_max = self._dspin(0, 1e6, an.get("map_tof_max_ns", 600.0))
        self.spin_map_tof_min.setSuffix(" ns")
        self.spin_map_tof_max.setSuffix(" ns")
        self.chk_baseline = QCheckBox("Subtract earliest delay")
        self.chk_baseline.setToolTip("Notebook 'Baseline subtraction': bsCNT = rfCNT - rfCNT[0].\n"
                                     "Only the corrected maps change; the fit is not affected.")
        self.chk_baseline.setChecked(bool(an.get("baseline_first_delay", False)))
        self.chk_baseline.stateChanged.connect(lambda *_: (self._save_display(), self._redraw()))
        g.addWidget(QLabel("TOF from:"), 0, 0); g.addWidget(self.spin_map_tof_min, 0, 1)
        g.addWidget(QLabel("TOF to:"), 1, 0); g.addWidget(self.spin_map_tof_max, 1, 1)
        g.addWidget(self.chk_baseline, 2, 0, 1, 2)
        btn_redraw = QPushButton("Redraw maps")
        btn_redraw.clicked.connect(lambda: (self._save_display(), self._redraw()))
        g.addWidget(btn_redraw, 3, 0, 1, 2)
        disp.setLayout(g)
        v.addWidget(disp)

        # ---- plot visibility
        plots = QGroupBox("Show plots")
        pl = QGridLayout()
        self.chk_plots = {}
        for i, nm in enumerate(self.ALL_PLOTS):
            cb = QCheckBox(nm)
            cb.setChecked(True)
            cb.stateChanged.connect(self._on_plot_visibility_changed)
            self.chk_plots[nm] = cb
            pl.addWidget(cb, i // 2, i % 2)
        plots.setLayout(pl)
        v.addWidget(plots)

        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        v.addWidget(self.status)
        v.addStretch()
        return v

    def _save_display(self):
        an = GLOBAL_SETTINGS["analysis"]
        an["baseline_first_delay"] = self.chk_baseline.isChecked()
        an["map_tof_min_ns"] = self.spin_map_tof_min.value()
        an["map_tof_max_ns"] = self.spin_map_tof_max.value()
        save_settings(GLOBAL_SETTINGS)

    def _create_customize_panel(self):
        v = QVBoxLayout()
        customize = QGroupBox("Customize Selected Plot")
        cust_layout = QVBoxLayout()

        self.plot_select_combo = QComboBox()
        self.plot_select_combo.addItems(self.ALL_PLOTS)
        self.plot_select_combo.currentTextChanged.connect(self._on_plot_selected_for_custom)
        cust_layout.addWidget(QLabel("Select Plot:"))
        cust_layout.addWidget(self.plot_select_combo)

        self.cmap_combo_analysis = QComboBox()
        self.cmap_combo_analysis.addItems(GLOBAL_SETTINGS["ui"]["colormaps"])
        self.cmap_combo_analysis.currentTextChanged.connect(self._on_analysis_cmap_changed)
        cust_layout.addWidget(QLabel("Colormap:"))
        cust_layout.addWidget(self.cmap_combo_analysis)

        limits_grid = QGridLayout()
        self.spin_plot_xmin = self._dspin(-1e12, 1e12, 0, 3)
        self.spin_plot_xmax = self._dspin(-1e12, 1e12, 0, 3)
        self.spin_plot_ymin = self._dspin(-1e12, 1e12, 0, 3)
        self.spin_plot_ymax = self._dspin(-1e12, 1e12, 0, 3)
        self.spin_plot_cmin = self._dspin(-1e12, 1e12, 0, 3, 0.01)
        self.spin_plot_cmax = self._dspin(-1e12, 1e12, 0, 3, 0.01)
        for s in (self.spin_plot_xmin, self.spin_plot_xmax, self.spin_plot_ymin, self.spin_plot_ymax):
            s.setKeyboardTracking(False)
            s.valueChanged.connect(self._on_plot_limit_changed)
        for s in (self.spin_plot_cmin, self.spin_plot_cmax):
            s.setKeyboardTracking(False)
            s.valueChanged.connect(self._on_plot_color_changed)
        for row, (lab, s) in enumerate([("X min:", self.spin_plot_xmin), ("X max:", self.spin_plot_xmax),
                                        ("Y min:", self.spin_plot_ymin), ("Y max:", self.spin_plot_ymax),
                                        ("Color min:", self.spin_plot_cmin), ("Color max:", self.spin_plot_cmax)]):
            limits_grid.addWidget(QLabel(lab), row, 0)
            limits_grid.addWidget(s, row, 1)
        cust_layout.addLayout(limits_grid)

        self.btn_reset_plot = QPushButton("Reset to Auto")
        self.btn_reset_plot.clicked.connect(self._reset_plot_limits)
        cust_layout.addWidget(self.btn_reset_plot)

        customize.setLayout(cust_layout)
        v.addWidget(customize)
        v.addStretch()
        return v

    # ------------------------------------------------------ customize panel
    def _limit_spins(self):
        return [self.spin_plot_xmin, self.spin_plot_xmax, self.spin_plot_ymin, self.spin_plot_ymax,
                self.spin_plot_cmin, self.spin_plot_cmax]

    def _on_plot_visibility_changed(self, state):
        if self._last_analysis is not None:
            self._redraw()

    def _pkey(self, plot_name):
        """Settings key of an image plot: pump-probe and difference maps keep separate colours."""
        if plot_name not in self.IMAGE_PLOTS:
            return plot_name
        ds = (self._last_analysis or {}).get("dataset", "sub")
        return f"{plot_name} [{'sub' if ds == 'sub' else 'tot'}]"

    def _on_plot_selected_for_custom(self, plot_name):
        """Load the selected plot's current limits and colours into the panel."""
        art = self._plot_artists.get(plot_name)
        if not self._last_analysis or not art:
            return
        ax = art["ax"]
        for s in self._limit_spins():
            s.blockSignals(True)
        self.cmap_combo_analysis.blockSignals(True)
        try:
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            self.spin_plot_xmin.setValue(xlim[0]); self.spin_plot_xmax.setValue(xlim[1])
            self.spin_plot_ymin.setValue(ylim[0]); self.spin_plot_ymax.setValue(ylim[1])
            is_image = plot_name in self.IMAGE_PLOTS and "im" in art
            for w in (self.cmap_combo_analysis, self.spin_plot_cmin, self.spin_plot_cmax):
                w.setEnabled(is_image)
            if is_image:
                cfg = GLOBAL_SETTINGS["plots"].get(self._pkey(plot_name), {})
                self.cmap_combo_analysis.setCurrentText(cfg.get("cmap", "viridis"))
                self.spin_plot_cmin.setValue(_safe_float(cfg.get("vmin", 0.0)))
                self.spin_plot_cmax.setValue(_safe_float(cfg.get("vmax", 0.4)))
        finally:
            for s in self._limit_spins():
                s.blockSignals(False)
            self.cmap_combo_analysis.blockSignals(False)

    def _on_analysis_cmap_changed(self):
        plot_name = self.plot_select_combo.currentText()
        if plot_name not in self.IMAGE_PLOTS:
            return
        GLOBAL_SETTINGS["plots"].setdefault(self._pkey(plot_name), {})["cmap"] = self.cmap_combo_analysis.currentText()
        save_settings(GLOBAL_SETTINGS)
        self._update_single_plot(plot_name)

    def _on_plot_limit_changed(self):
        plot_name = self.plot_select_combo.currentText()
        art = self._plot_artists.get(plot_name)
        if not self._last_analysis or not art:
            return
        ax = art["ax"]
        xmin, xmax = self.spin_plot_xmin.value(), self.spin_plot_xmax.value()
        ymin, ymax = self.spin_plot_ymin.value(), self.spin_plot_ymax.value()
        if xmin != xmax:
            ax.set_xlim(xmin, xmax)
        if ymin != ymax and not (ax.get_yscale() == "log" and min(ymin, ymax) <= 0):
            ax.set_ylim(ymin, ymax)
        self.canvas.draw_idle()

    def _on_plot_color_changed(self):
        plot_name = self.plot_select_combo.currentText()
        if plot_name not in self.IMAGE_PLOTS:
            return
        cfg = GLOBAL_SETTINGS["plots"].setdefault(self._pkey(plot_name), {})
        cfg["vmin"] = self.spin_plot_cmin.value()
        cfg["vmax"] = self.spin_plot_cmax.value()
        save_settings(GLOBAL_SETTINGS)
        self._update_single_plot(plot_name)

    def _reset_plot_limits(self):
        plot_name = self.plot_select_combo.currentText()
        art = self._plot_artists.get(plot_name)
        if not self._last_analysis or not art:
            return
        ax = art["ax"]
        ax.relim()
        ax.autoscale_view()
        self._on_plot_selected_for_custom(plot_name)
        self.canvas.draw_idle()

    def _update_single_plot(self, plot_name):
        """Apply the saved colormap and colour limits to an image plot (data unchanged)."""
        art = self._plot_artists.get(plot_name)
        if not art or "im" not in art:
            return
        cfg = GLOBAL_SETTINGS["plots"].get(self._pkey(plot_name), {})
        im = art["im"]
        im.set_cmap(cfg.get("cmap", "viridis"))
        im.set_clim(_safe_float(cfg.get("vmin", 0.0)), _safe_float(cfg.get("vmax", 0.4)))
        self.canvas.draw_idle()

    # -------------------------------------------------------------- running
    def _n_files(self):
        d = self.data
        return int(d["sets"]["tot"]["analog"].shape[0] if "sets" in d else d["analog"].shape[0])

    def _defaults(self):
        an = GLOBAL_SETTINGS["analysis"]
        n_files = n_files_of(self.data)
        return {
            "dataset": an.get("dataset", "sub") if an.get("dataset") in ("tot", "sub") else "sub",
            "l0_mm": _safe_float(GLOBAL_SETTINGS["fit"].get("t0_fixed_mm", 142.378)),
            "n_start": int(an.get("file_start", 0)),
            # -1 (or any value past the end) means "up to the newest file"
            "n_stop": n_files if int(an.get("file_stop", -1)) < 0 else min(int(an.get("file_stop")), n_files),
            "scans": str(an.get("scans", "all")),
            "directions": an.get("directions", "both") if an.get("directions") in DIRECTIONS else "both",
            "model": an.get("model", "two_exp") if an.get("model") in FIT_MODELS else "two_exp",
            "sc_correction": bool(an.get("sc_correction", True)),
            "edge_tof_min": _safe_float(an["edge_detection"].get("tof_min_ns", 360.0)),
            "edge_tof_max": _safe_float(an["edge_detection"].get("tof_max_ns", 395.0)),
            "edge_level": _safe_float(an["edge_detection"].get("level", 35.0)),
            "fit_tof_min": _safe_float(an["fitting"].get("tof_min_ns", 370.0)),
            "fit_tof_max": _safe_float(an["fitting"].get("tof_max_ns", 400.0)),
            "fft": bool(an["fft"].get("enabled", True)),
            "fft_channel": an["fft"].get("channel", "AVG"),
            "fft_file_start": int(an["fft"].get("file_start", 0)),
            "fft_file_end": (n_files if int(an["fft"].get("file_end", -1)) < 0
                             else min(int(an["fft"].get("file_end")), n_files)),
            "fft_tof_min": _safe_float(an["fft"].get("tof_min_ns", 100.0)),
            "fft_tof_max": _safe_float(an["fft"].get("tof_max_ns", 500.0)),
        }

    def _save_params(self, p):
        an = GLOBAL_SETTINGS["analysis"]
        GLOBAL_SETTINGS["fit"]["t0_fixed_mm"] = p["l0_mm"]
        an["dataset"] = p.get("dataset", "sub")
        an["file_start"] = p["n_start"]
        n_files = self._n_files()
        an["file_stop"] = -1 if p["n_stop"] >= n_files else p["n_stop"]  # -1: follow the newest file
        an["scans"] = p["scans"]
        an["directions"] = p.get("directions", "both")
        an["model"] = p["model"]
        an["sc_correction"] = p["sc_correction"]
        an["edge_detection"].update(tof_min_ns=p["edge_tof_min"], tof_max_ns=p["edge_tof_max"], level=p["edge_level"])
        an["fitting"].update(tof_min_ns=p["fit_tof_min"], tof_max_ns=p["fit_tof_max"])
        an["fft"].update(enabled=p["fft"], channel=p["fft_channel"], file_start=p["fft_file_start"],
                         file_end=-1 if p["fft_file_end"] >= n_files else p["fft_file_end"],
                         tof_min_ns=p["fft_tof_min"], tof_max_ns=p["fft_tof_max"])
        save_settings(GLOBAL_SETTINGS)

    def run_analysis(self):
        """Ask for the settings in the wizard, then run."""
        if self._analysis_worker is not None and self._analysis_worker.isRunning():
            return
        wiz = AnalysisWizard(self, self.folder, self.data, self._defaults())
        if wiz.exec_() != QDialog.Accepted:
            return
        self.start_analysis(wiz.params())

    def start_analysis(self, params):
        """Run with the given settings (keys as returned by AnalysisWizard.params)."""
        if self._analysis_worker is not None and self._analysis_worker.isRunning():
            logger.warning("Analysis already running")
            return
        p = dict(self._defaults(), **params)
        self._save_params(p)
        mw = self.main_window
        if mw is not None and getattr(mw, "_baseline_params", None):
            p["baseline_note"] = "the data are baseline-subtracted (main window)"
        self.status.setText("Running analysis...")
        self.btn_run.setEnabled(False)
        self.btn_refit.setEnabled(False)
        self.btn_rerun.setEnabled(False)
        self._n_files_at_start = self._n_files()
        self._analysis_worker = AnalysisWorker(self.folder, data_view(self.data, p["dataset"], for_analysis=True), p)
        self._analysis_worker.progress.connect(lambda v: self.status.setText(f"Analysis: {v}%"))
        self._analysis_worker.finished.connect(self._on_analysis_finished)
        self._analysis_worker.start()

    def _status_text(self, result):
        parts = [f"Data: {SET_LABELS[result['dataset']]}."]
        if result["scan_ids"]:
            parts.append(f"Folded scans {_compact_ids(result['scan_ids'])} ({result['directions']}, "
                         f"{result['n_sweeps']} sweeps) onto {result['Npts']} delays.")
        if result["sc_applied"]:
            if result["sc_ok"]:
                # report what the correction does; a and b alone are meaningless when there is no shift
                sh = (result["edge_fit"][0] - result["edge_fit"]).astype(int)
                if not np.any(sh):
                    parts.append("Space charge: no shift found, the correction changes nothing.")
                else:
                    parts.append(f"Space charge: rows shifted by {sh.min():+d} to {sh.max():+d} samples.")
            else:
                parts.append("Space charge: edge fit failed, not corrected.")
        else:
            parts.append("Space charge: off.")
        parts.append(f"Fit {result['model_name']}: " + ("converged." if result["fit_success"] else "FAILED."))
        parts += result.get("notes", [])
        return " ".join(parts)

    def _update_summary(self, result):
        p = result["params"]
        rows = [f"<b>Data</b> {SET_LABELS[result['dataset']]}",
                f"<b>Files</b> {p['n_start']}–{p['n_stop'] - 1}, scans {_compact_ids(result['scan_ids']) or '–'} "
                f"({result.get('directions', 'both')}), {result['Npts']} delays",
                f"<b>l0</b> {p['l0_mm']:.4f} mm"]
        if result["fit_success"] and result["t_unit"] == "fs":
            t0 = result["p"][0]
            l0_new = p["l0_mm"] + t0 * 1e-15 * PhysicalConstants.SPEED_OF_LIGHT / 2 * 1e3
            rows.append(f"&nbsp;&nbsp;fitted t0 = {t0:.1f} fs → l0 for t0 = 0: {l0_new:.4f} mm")
        if p["sc_correction"]:
            shift = ""
            if result.get("sc_ok"):
                sh = (result["edge_fit"][0] - result["edge_fit"]).astype(int)
                shift = f", shift {sh.min():+d} to {sh.max():+d} samples" if np.any(sh) else ", no shift found"
            elif result.get("sc_ok") is False:
                shift = ", edge fit failed (not corrected)"
            rows.append(f"<b>Space charge</b> {p['edge_tof_min']:.1f}–{p['edge_tof_max']:.1f} ns, "
                        f"level {p['edge_level']:.4g}{shift}")
        else:
            rows.append("<b>Space charge</b> off")
        s1, s2 = result["fit_window"]
        rows.append(f"<b>Dynamics</b> {self.TOF[s1]:.1f}–{self.TOF[s2 - 1]:.1f} ns, {result['model_name']}")
        if result["fit_success"]:
            rows += ["&nbsp;&nbsp;" + line for line in
                     format_fit_params(result["model_name"], result["p"], result["perr"])]
        elif result.get("fit_message"):
            rows.append(f"&nbsp;&nbsp;<span style='color:#a00'>fit failed: {result['fit_message']}</span>")
        self.summary.setText("<br>".join(rows))

    def _log_fit(self, result):
        logger.info(f"=== FIT RESULTS ({result['model_name']}, success={result['fit_success']}) ===")
        for line in format_fit_params(result["model_name"], result["p"], result["perr"]):
            logger.info("  " + line)

    def _on_analysis_finished(self, result):
        self.btn_run.setEnabled(True)
        self.btn_rerun.setEnabled(self._last_analysis is not None or "error" not in result)
        if "error" in result:
            self.status.setText(f"Error: {result['error']}")
            QMessageBox.critical(self, "Analysis Error", result["error"])
            return
        result["params"] = dict(self._analysis_worker.params) if self._analysis_worker else {}
        result["dataset"] = result["params"].get("dataset", "sub")
        result["n_files_at_run"] = getattr(self, "_n_files_at_start", self._n_files())
        self._last_analysis = result
        self.btn_refit.setEnabled(True)
        self.btn_export_csv.setEnabled(bool(result.get("fit_success")))
        self._log_fit(result)
        self.status.setText(self._status_text(result))
        self._update_summary(result)
        self._redraw()

    def rerun(self):
        """The last analysis again; a range that ended at the newest file now ends at the new newest file."""
        r = self._last_analysis
        if not r:
            return
        p = dict(r["params"])
        p.pop("baseline_note", None)
        n_then, n_now = r.get("n_files_at_run", 0), self._n_files()
        if p.get("n_stop", 0) >= n_then:
            p["n_stop"] = n_now
        if p.get("fft_file_end", 0) >= n_then:
            p["fft_file_end"] = n_now
        self.start_analysis(p)

    def data_changed(self, reason=None):
        """Called by the main window when its data change; marks the shown analysis as out of date."""
        r = self._last_analysis
        if r is None:
            return
        if reason is None:
            k = self._n_files() - r.get("n_files_at_run", self._n_files())
            if k <= 0:
                return
            reason = f"{k} new file{'s' if k != 1 else ''} since this analysis"
        self.status.setText(f"OUT OF DATE: {reason}. Press 'Run again' to update. | " + self._status_text(r))

    def refit_only(self):
        """Ask for the dynamics window and model in a pop-up, then refit."""
        result = self._last_analysis
        if not result:
            return
        p = result["params"]
        dlg = make_refit_dialog(self, self.TOF, result["t_fs"], result["rfCNT"],
                                p["fit_tof_min"], p["fit_tof_max"], result["model_name"])
        if dlg.exec_() != QDialog.Accepted:
            return
        v = dlg.values()
        self.refit(v["fit_tof_min"], v["fit_tof_max"], v["model"])

    def refit(self, fit_tof_min, fit_tof_max, model_name):
        """Re-sum the corrected CNT in the window and refit (no re-folding, no new space-charge fit)."""
        result = self._last_analysis
        if not result:
            return
        s1, s2 = tof_window(self.TOF, fit_tof_min, fit_tof_max)
        S = np.sum(result["rfCNT"][:, s1:s2], axis=1)
        fit = fit_dynamics(result["t_fs"], S, model_name)
        result.update(S=S, fit_window=(s1, s2), model_name=model_name, p=fit["p"], perr=fit["perr"],
                      pcov=fit["pcov"], p0=fit["p0"], fit_success=fit["success"], fit_message=fit["message"])
        result["params"].update(fit_tof_min=fit_tof_min, fit_tof_max=fit_tof_max, model=model_name)
        result["notes"] = [n for n in result.get("notes", []) if not n.startswith("fit did not converge")]
        if not fit["success"]:
            result["notes"].append(f"fit did not converge ({fit['message']}); the curve shown is the starting guess")
        self._save_params(result["params"])
        self._log_fit(result)
        self.btn_export_csv.setEnabled(bool(fit["success"]))
        self.status.setText(self._status_text(result))
        self._update_summary(result)
        self._redraw()

    def refresh_energy_axis(self):
        """Called by the main window when photon energy, TOF offset or work function change."""
        if self._last_analysis is not None and self.chk_plots["SC Corr BE"].isChecked():
            self._redraw()

    def closeEvent(self, event):
        if self._analysis_worker is not None and self._analysis_worker.isRunning():
            self._analysis_worker.wait()
        event.accept()

    # ---------------------------------------------------------- export CSV
    def _export_fit_to_csv(self):
        result = self._last_analysis
        if not result:
            QMessageBox.warning(self, "No Data", "Run analysis first")
            return
        folder_name = os.path.basename(self.folder) if self.folder else "analysis"
        filename, _ = QFileDialog.getSaveFileName(self, "Export Fit Results to CSV",
                                                  f"{folder_name}_fit_results.csv", "CSV Files (*.csv)")
        if not filename:
            return
        try:
            self.write_fit_csv(filename, result)
            self.status.setText(f"Exported to {os.path.basename(filename)}")
            QMessageBox.information(self, "Export Successful", f"Fit results saved to:\n{filename}")
        except Exception as e:
            logger.exception(f"CSV export failed: {e}")
            QMessageBox.critical(self, "Export Failed", f"Failed to export CSV:\n{e}")

    def write_fit_csv(self, filename, result):
        import csv
        model_name = result["model_name"]
        model = FIT_MODELS[model_name]
        p, perr, t_fs, S = result["p"], result["perr"], result["t_fs"], result["S"]
        s1, s2 = result["fit_window"]
        with open(filename, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["# TOF Analysis Fit Results"])
            w.writerow([f"# Folder: {self.folder}"])
            w.writerow([f"# Data: {SET_LABELS[result.get('dataset', 'sub')]}"])
            w.writerow([f"# Model: {model_name}"])
            w.writerow([f"# Fit Success: {result['fit_success']} ({result.get('fit_message', '')})"])
            w.writerow([f"# Scans: {_compact_ids(result['scan_ids']) or 'none (no log.dat)'} "
                        f"({result.get('directions', 'both')}, {result.get('n_sweeps')} sweeps); delays: {result['Npts']}"])
            if result.get("counts") is not None:
                w.writerow([f"# Files per delay: {int(np.min(result['counts']))}-{int(np.max(result['counts']))}"])
            w.writerow([f"# Dynamics window: TOF {self.TOF[s1]:.2f}-{self.TOF[s2 - 1]:.2f} ns (columns {s1}-{s2 - 1})"])
            if result["sc_applied"] and result["sc_ok"]:
                a, b, c = result["sc_params"]
                w.writerow([f"# Space charge a*tau/(b+tau)+c: a={a:.6g}, b={b:.6g}, c={c:.6g}"])
            w.writerow([])
            w.writerow(["# FIT PARAMETERS"])
            w.writerow(["Parameter", "Value", "Error", "Units"])
            for name, val, err in zip(model["params"], p, perr):
                w.writerow([name, f"{val:.6f}", f"{err:.6f}", "fs" if name in TIME_PARAMS else "a.u."])
            w.writerow([])
            w.writerow(["# DYNAMICS DATA"])
            w.writerow([f"Delay_{result['t_unit']}", "Signal", "Fit", "Residuals"])
            fit_curve = model["func"](t_fs, *p)
            for ti, si, fi in zip(t_fs, S, fit_curve):
                w.writerow([f"{ti:.6f}", f"{si:.6e}", f"{fi:.6e}", f"{si - fi:.6e}"])
        logger.info(f"Fit results exported to: {filename}")

    # ------------------------------------------------------------- drawing
    def _redraw(self):
        if self._last_analysis is not None:
            self._create_or_update_artists(self._last_analysis)

    def _create_or_update_artists(self, result):
        self.figure.clear()
        self._plot_artists = {}
        visible = [name for name in self.ALL_PLOTS if self.chk_plots[name].isChecked()]
        if not visible:
            self.canvas.draw_idle()
            return
        ncols = min(len(visible), 3)
        nrows = (len(visible) + 2) // 3
        draw = {
            "Raw Avg": self._draw_raw, "Folded": self._draw_folded, "SC Corrected": self._draw_corrected,
            "SC Corr BE": self._draw_be, "FFT": self._draw_fft,
            "Dynamics Log": lambda ax, r: self._draw_dynamics(ax, r, log=True),
            "Dynamics Lin": lambda ax, r: self._draw_dynamics(ax, r, log=False),
            "Residuals": self._draw_residuals,
        }
        for idx, name in enumerate(visible):
            ax = self.figure.add_subplot(nrows, ncols, idx + 1)
            self._plot_artists[name] = {"ax": ax}
            try:
                draw[name](ax, result)
            except Exception as e:
                logger.exception(f"Plot '{name}' failed")
                ax.text(0.5, 0.5, f"{name} failed:\n{e}", ha="center", va="center", transform=ax.transAxes)
        self._artists_initialized = True
        self.canvas.draw_idle()
        self._on_plot_selected_for_custom(self.plot_select_combo.currentText())

    def _map_columns(self):
        return tof_window(self.TOF, self.spin_map_tof_min.value(), self.spin_map_tof_max.value())

    def _image(self, ax, name, x, y, M, use_imshow=False):
        cfg = GLOBAL_SETTINGS["plots"].get(self._pkey(name), {})
        kw = dict(cmap=cfg.get("cmap", "viridis"), vmin=_safe_float(cfg.get("vmin", 0.0)),
                  vmax=_safe_float(cfg.get("vmax", 0.4)))
        if use_imshow:
            im = ax.imshow(M, aspect="auto", origin="lower", interpolation="nearest",
                           extent=[x[0], x[-1], y[0], y[-1]], **kw)
        else:
            im = ax.pcolormesh(x, y, M, shading="auto", **kw)
        cbar = self.figure.colorbar(im, ax=ax)
        cbar.set_label("norm. intensity")
        self._plot_artists[name].update(im=im, cbar=cbar)
        return im

    def _delay_label(self, result):
        return "Delay (fs)" if result["t_unit"] == "fs" else "File in range"

    def _corrected(self, result, key="rfCNT"):
        M = result[key]
        if self.chk_baseline.isChecked():
            M = M - M[int(np.argmin(result["t_fs"]))]
        return M

    def _draw_raw(self, ax, result):
        i1, i2 = self._map_columns()
        arr = -np.asarray(data_view(self.data, result["dataset"])["analog"])[:, i1:i2]
        x, arr = reduce_columns(self.TOF[i1:i2], arr)
        self._image(ax, "Raw Avg", x, np.array([0, arr.shape[0]]), normalise_max_abs(arr), use_imshow=True)
        for n in (result["n_start"], result["n_stop"]):
            ax.axhline(n, color="w", lw=0.8, ls="--")
        ax.set_title(f"Raw −AVG ({SET_SHORT[result['dataset']]}), all files\n(dashed = analysis range)", fontsize=9)
        ax.set_xlabel("TOF (ns)")
        ax.set_ylabel("File index")

    def _tof_at(self, columns):
        return np.interp(columns, np.arange(self.TOF.size), self.TOF)

    def _draw_folded(self, ax, result):
        i1, i2 = self._map_columns()
        t = result["t_fs"]
        x, M = reduce_columns(self.TOF[i1:i2], result["fCNT"][:, i1:i2])
        self._image(ax, "Folded", x, t, normalise_max_abs(M))
        c0, c1 = result["edge_window"]
        ax.axvline(self.TOF[c0], color="w", lw=0.6, ls=":")
        ax.axvline(self.TOF[c1 - 1], color="w", lw=0.6, ls=":")
        if result["edge_raw"] is not None:
            ax.plot(self._tof_at(c0 + result["edge_raw"]), t, "w.", ms=3, label="edge")
            ax.plot(self._tof_at(c0 + result["edge_fit"]), t, "r-", lw=1, label="edge fit")
            ax.legend(fontsize=7, loc="upper right")
        ax.set_xlim(x[0], x[-1])
        ax.set_title(f"Folded CNT ({SET_SHORT[result['dataset']]})\n(dotted = space-charge edge window)", fontsize=9)
        ax.set_xlabel("TOF (ns)")
        ax.set_ylabel(self._delay_label(result))

    def _draw_corrected(self, ax, result):
        i1, i2 = self._map_columns()
        t = result["t_fs"]
        x, M = reduce_columns(self.TOF[i1:i2], self._corrected(result)[:, i1:i2])
        self._image(ax, "SC Corrected", x, t, normalise_max_abs(M))
        s1, s2 = result["fit_window"]
        ax.axvline(self.TOF[s1], color="w", lw=0.8, ls="--")
        ax.axvline(self.TOF[s2 - 1], color="w", lw=0.8, ls="--")
        title = (f"Corrected CNT ({SET_SHORT[result['dataset']]})" if result["sc_applied"]
                 else f"Folded CNT ({SET_SHORT[result['dataset']]}, no SC correction)")
        if self.chk_baseline.isChecked():
            title += " − earliest delay"
        ax.set_title(title + "\n(dashed = dynamics window)", fontsize=9)
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel("TOF (ns)")
        ax.set_ylabel(self._delay_label(result))

    def _draw_be(self, ax, result):
        cal = CalibrationConstants()
        hv = cal.PHOTON_ENERGY_EV
        be = tof_to_binding_energy(self.TOF, hv, cal)
        be_lo, be_hi = -5.0, hv - cal.WORK_FUNCTION_EV
        # Same TOF range as the other maps: per eV, the slowest electrons (t -> infinity, BE -> hv - W)
        # are weighted by t^3 and would otherwise swamp the colour scale.
        m1, m2 = self._map_columns()
        in_map = np.zeros(self.TOF.size, bool)
        in_map[m1:m2] = True
        cols = np.where(in_map & np.isfinite(be) & (be >= be_lo) & (be <= be_hi))[0]
        if cols.size < 2:
            ax.text(0.5, 0.5, "No TOF samples of the map range lie in BE -5 eV to hν - W;\n"
                              "check the energy calibration and the map TOF range",
                    ha="center", va="center", transform=ax.transAxes)
            return
        i1, i2 = int(cols.min()), int(cols.max()) + 1
        M = self._corrected(result)[:, i1:i2]
        if cal.JACOBIAN:
            M = M * energy_density_factor(self.TOF[i1:i2], cal)[None, :]
        # BE is not linear in TOF: pcolormesh with the real BE of each column
        y, M = reduce_columns(be[i1:i2], M)
        self._image(ax, "SC Corr BE", result["t_fs"], y, normalise_max_abs(M).T)
        self._plot_artists["SC Corr BE"]["cbar"].set_label("norm. intensity per eV" if cal.JACOBIAN
                                                           else "norm. intensity per TOF sample")
        ax.set_ylim(np.nanmin(y), np.nanmax(y))
        ax.set_title(f"Corrected CNT ({SET_SHORT[result['dataset']]}) vs BE\nhν = {hv:.2f} eV, "
                     f"{'Jacobian applied' if cal.JACOBIAN else 'no Jacobian'}", fontsize=9)
        ax.set_xlabel(self._delay_label(result))
        ax.set_ylabel("BE (eV)")

    def _draw_fft(self, ax, result):
        fft = result.get("fft")
        if not fft or fft["N"] < 3:
            ax.text(0.5, 0.5, "No FFT", ha="center", va="center", transform=ax.transAxes)
            return
        N = fft["N"]
        k = np.arange(1, N // 2 + 1)
        ax.semilogy(k, fft["power"][1:N // 2 + 1], "k-", lw=0.7)
        a, b = fft["files"]
        title = f"FFT of {fft['channel']} (files {a}-{b - 1})"
        if fft.get("dt"):
            title += f"\nperiod (s) = {N * fft['dt']:.0f} / bin"
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Frequency bin")
        ax.set_ylabel("|FFT|")
        ax.grid(True, alpha=0.3)

    def _fit_curve(self, result, t):
        model = FIT_MODELS.get(result.get("model_name"))
        p = result.get("p")
        if model is None or p is None or len(p) != len(model["params"]):
            return None
        return model["func"](np.asarray(t, float), *p)

    def _draw_dynamics(self, ax, result, log=False):
        t, S = result["t_fs"], result["S"]
        s1, s2 = result["fit_window"]
        colours = {"forward": "tab:blue", "backward": "tab:red"}
        for name, sw in ((result.get("sweeps") or {}).items() if not log else ()):
            Sd = np.sum(sw["rfCNT"][:, s1:s2], axis=1)
            ax.plot(sw["t"], Sd, "o", ms=2.5, mfc="none", color=colours[name], alpha=0.7,
                    label=f"{name} only ({sw['n_sweeps']} sweeps, scaled)")
        ax.plot(t, S, "ko", ms=3, label="Data (both)" if result.get("sweeps") else "Data")
        tt = np.linspace(np.min(t), np.max(t), 1000)
        fc = self._fit_curve(result, tt)
        if fc is not None:
            ax.plot(tt, fc, "r-", lw=1.2, label="Fit" if result["fit_success"] else "Start guess (fit failed)")
        if log:
            ax.set_yscale("log")
        s1, s2 = result["fit_window"]
        ax.set_title(f"Dynamics ({'log' if log else 'linear'})\nTOF {self.TOF[s1]:.1f}-{self.TOF[s2 - 1]:.1f} ns",
                     fontsize=9)
        ax.set_xlabel(self._delay_label(result))
        ax.set_ylabel("Counts in window")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    def _draw_residuals(self, ax, result):
        t, S = result["t_fs"], result["S"]
        fc = self._fit_curve(result, t)
        if fc is not None:
            ax.plot(t, S - fc, "ko", ms=2)
        ax.axhline(0, color="r", ls="--", lw=1)
        ax.set_title("Residuals")
        ax.set_xlabel(self._delay_label(result))
        ax.set_ylabel("Data - Fit")
        ax.grid(True, alpha=0.3)

class BaselineWindow(QMainWindow):
    """Choose baseline (reference) files and how to subtract them from the data."""

    def __init__(self, parent, baseline_folder, baseline_data):
        super().__init__()
        self.setWindowTitle(f"Baseline Subtraction: {os.path.basename(baseline_folder)}")
        self.resize(1200, 800)
        self.parent_window = parent
        self.baseline_folder = baseline_folder
        self.baseline_data = baseline_data
        self.baseline_tof = np.asarray(baseline_data["tof"], float)
        self.baseline_sets = baseline_data["sets"]
        self._updating = False
        self.cbar = None
        self._current_mesh = None
        self._setup_ui()
        self._check_file_compatibility()
        self._update_baseline_view()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        controls = QWidget()
        controls.setLayout(self._create_controls())
        layout.addWidget(_scrolled(controls), 1)
        layout.addLayout(self._create_viewer(), 4)

    def _create_controls(self):
        v = QVBoxLayout()
        intro = QLabel(
            "<b>Baseline subtraction</b><br>The baseline is a second measurement (for example probe only) "
            "recorded with the same TOF settings.<br>"
            "<b>Total average</b>: the mean spectrum of the baseline files in the ROI is subtracted from "
            "every data file.<br>"
            "<b>File-by-file</b>: data file n minus baseline file n, for every n present in both folders. "
            "The ROI then only selects which baseline files are shown here and in the blue profile.<br>"
            "<b>Load profiles</b> only overlays the profiles in the main window; the data stay unchanged.")
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.RichText)
        v.addWidget(intro)

        roi_group = QGroupBox("Baseline ROI (file index)")
        roi_layout = QGridLayout()
        n_files = n_files_of(self.baseline_data)
        self.spin_file_start = QSpinBox()
        self.spin_file_start.setRange(0, max(0, n_files - 1))
        self.spin_file_start.setValue(0)
        self.spin_file_start.valueChanged.connect(self._update_baseline_view)
        self.spin_file_end = QSpinBox()
        self.spin_file_end.setRange(1, n_files)
        self.spin_file_end.setValue(n_files)
        self.spin_file_end.setToolTip("Exclusive: files start..end-1")
        self.spin_file_end.valueChanged.connect(self._update_baseline_view)
        roi_layout.addWidget(QLabel("First file:"), 0, 0)
        roi_layout.addWidget(self.spin_file_start, 0, 1)
        roi_layout.addWidget(QLabel("Last file (excl.):"), 1, 0)
        roi_layout.addWidget(self.spin_file_end, 1, 1)
        roi_group.setLayout(roi_layout)
        v.addWidget(roi_group)

        mode_group = QGroupBox("Subtraction mode")
        mode_layout = QVBoxLayout()
        self.chk_file_by_file = QCheckBox("File-by-file subtraction")
        self.chk_file_by_file.stateChanged.connect(self._on_mode_changed)
        mode_layout.addWidget(self.chk_file_by_file)
        self.label_mode_info = QLabel("Mode: Total Average")
        self.label_mode_info.setWordWrap(True)
        mode_layout.addWidget(self.label_mode_info)
        mode_group.setLayout(mode_layout)
        v.addWidget(mode_group)

        display_group = QGroupBox("Display")
        dg = QVBoxLayout()
        self.set_combo = QComboBox()
        self.set_combo.addItems([SET_LABELS[k] for k in SET_KEYS])
        self.set_combo.currentIndexChanged.connect(self._update_baseline_view)
        dg.addWidget(QLabel("Data set (shown):"))
        dg.addWidget(self.set_combo)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Averaging (Analog)", "Counting"])
        self.mode_combo.currentIndexChanged.connect(self._update_baseline_view)
        dg.addWidget(QLabel("Channel:"))
        dg.addWidget(self.mode_combo)
        sub_note = QLabel("The subtraction is applied to all three data sets of every file: pump on, pump off and "
                          "on − off, each minus the same data set of the baseline.")
        sub_note.setWordWrap(True)
        sub_note.setStyleSheet("QLabel { color:#555; font-size:11px; }")
        dg.addWidget(sub_note)
        display_group.setLayout(dg)
        v.addWidget(display_group)

        viz_group = QGroupBox("TOF range shown (display only)")
        viz_layout = QGridLayout()
        self.spin_tof_min = QDoubleSpinBox()
        self.spin_tof_min.setDecimals(1)
        self.spin_tof_min.setRange(-1e12, 1e12)
        self.spin_tof_min.setValue(float(np.nanmin(self.baseline_tof)))
        self.spin_tof_min.valueChanged.connect(self._update_baseline_view)
        self.spin_tof_max = QDoubleSpinBox()
        self.spin_tof_max.setDecimals(1)
        self.spin_tof_max.setRange(-1e12, 1e12)
        self.spin_tof_max.setValue(float(np.nanmax(self.baseline_tof)))
        self.spin_tof_max.valueChanged.connect(self._update_baseline_view)
        viz_layout.addWidget(QLabel("TOF min (ns):"), 0, 0)
        viz_layout.addWidget(self.spin_tof_min, 0, 1)
        viz_layout.addWidget(QLabel("TOF max (ns):"), 1, 0)
        viz_layout.addWidget(self.spin_tof_max, 1, 1)
        viz_group.setLayout(viz_layout)
        v.addWidget(viz_group)

        self.btn_load_profiles = QPushButton("Load Profiles (overlay only)")
        self.btn_load_profiles.clicked.connect(self._load_profiles_only)
        v.addWidget(self.btn_load_profiles)
        self.btn_apply = QPushButton("Apply Subtraction")
        self.btn_apply.clicked.connect(self._apply_subtraction)
        v.addWidget(self.btn_apply)
        self.btn_cancel = QPushButton("Cancel (restore original data)")
        self.btn_cancel.clicked.connect(self._cancel)
        v.addWidget(self.btn_cancel)
        self.status_label = QLabel("Ready")
        self.status_label.setWordWrap(True)
        v.addWidget(self.status_label)
        v.addStretch()
        return v

    def _create_viewer(self):
        v = QVBoxLayout()
        self.figure = Figure(figsize=(10, 8), dpi=100)
        self.gs = GridSpec(2, 2, figure=self.figure, width_ratios=[8, 2], height_ratios=[2, 8],
                           wspace=0.0, hspace=0.0)
        self.ax_hprof = self.figure.add_subplot(self.gs[0, 0])
        self.ax_main = self.figure.add_subplot(self.gs[1, 0], sharex=self.ax_hprof)
        self.ax_vprof = self.figure.add_subplot(self.gs[1, 1], sharey=self.ax_main)
        self.ax_cbar = self.figure.add_subplot(self.gs[0, 1])
        self.canvas = FigureCanvas(self.figure)
        v.addWidget(self.canvas)
        return v

    def _check_file_compatibility(self):
        data = self.parent_window.data
        parent_files = n_files_of(data) if data else 0
        baseline_files = n_files_of(self.baseline_data)
        if baseline_files < parent_files:
            self.chk_file_by_file.setEnabled(False)
            self.chk_file_by_file.setChecked(False)
            self.status_label.setText(f"File-by-file mode unavailable: the baseline has {baseline_files} files, "
                                      f"the data {parent_files}. Only the averaged subtraction is possible.")
        else:
            self.chk_file_by_file.setEnabled(True)
            self.status_label.setText("Ready")

    def _on_mode_changed(self, state):
        self.label_mode_info.setText("Mode: File-by-file (data file n − baseline file n)"
                                     if self.chk_file_by_file.isChecked() else "Mode: Total Average (ROI mean)")

    def _update_baseline_view(self):
        if self._updating:
            return
        self._updating = True
        try:
            mode = self.mode_combo.currentIndex()
            # same sign rule as the main viewer: AVG negated, CNT as is
            S = self.baseline_sets[SET_KEYS[self.set_combo.currentIndex()]]
            intensity = (S["analog"] if mode == 0 else S["counting"]) * (-1.0 if mode == 0 else 1.0)
            file_start, file_end = self.spin_file_start.value(), self.spin_file_end.value()
            if file_start >= file_end:
                self.status_label.setText("The first file must come before the last.")
                return
            lo, hi = sorted((self.spin_tof_min.value(), self.spin_tof_max.value()))
            idx_tof = np.where((self.baseline_tof >= lo) & (self.baseline_tof <= hi))[0]
            if idx_tof.size < 2:
                idx_tof = np.arange(self.baseline_tof.size)
            tof_sel = self.baseline_tof[idx_tof]
            data_sel = intensity[file_start:file_end][:, idx_tof]
            x, shown = reduce_columns(tof_sel, data_sel)
            file_indices = np.arange(file_start, file_end)
            self.ax_main.clear()
            self._current_mesh = self.ax_main.pcolormesh(x, file_indices, normalise_max_abs(shown),
                                                         cmap="viridis", vmin=0.0, vmax=0.4, shading="auto")
            self.ax_main.set_xlim(float(x.min()), float(x.max()))
            self.ax_main.set_ylim(file_start, file_end)
            self.ax_main.set_xlabel("TOF (ns)")
            self.ax_main.set_ylabel("File index")
            self.ax_hprof.clear()
            self.ax_vprof.clear()
            self.ax_hprof.plot(tof_sel, data_sel.mean(axis=0), "k-", lw=0.5)
            self.ax_hprof.set_xlim(float(x.min()), float(x.max()))
            self.ax_vprof.plot(data_sel.mean(axis=1), file_indices, "k-", lw=0.5)
            self.ax_vprof.set_ylim(file_start, file_end)
            plt.setp(self.ax_hprof.get_xticklabels(), visible=False)
            plt.setp(self.ax_vprof.get_yticklabels(), visible=False)
            self.ax_cbar.cla()
            self.cbar = self.figure.colorbar(self._current_mesh, cax=self.ax_cbar)
            self.canvas.draw_idle()
        finally:
            self._updating = False

    def _roi(self):
        return self.spin_file_start.value(), self.spin_file_end.value()

    def _apply_subtraction(self):
        file_start, file_end = self._roi()
        if file_start >= file_end:
            QMessageBox.warning(self, "Invalid ROI", "The first file must come before the last.")
            return
        ok = self.parent_window._apply_baseline_subtraction({
            "baseline_data": self.baseline_data, "file_start": file_start, "file_end": file_end,
            "file_by_file": self.chk_file_by_file.isChecked()})
        self.status_label.setText("Subtraction applied." if ok else "Subtraction failed, see the message.")

    def _load_profiles_only(self):
        file_start, file_end = self._roi()
        if file_start >= file_end:
            QMessageBox.warning(self, "Invalid ROI", "The first file must come before the last.")
            return
        self.parent_window.show_baseline_profiles(self.baseline_data, file_start, file_end)
        self.status_label.setText("Baseline profiles shown in the main window (data unchanged).")

    def _cancel(self):
        self.parent_window._reset_baseline()
        self.close()


class TOFExplorer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TOF Explorer 2026 – chopper")
        from PyQt5.QtWidgets import QDesktopWidget
        screen = QDesktopWidget().screenGeometry()
        self.resize(max(int(screen.width() * 0.85), 1200), max(int(screen.height() * 0.80), 700))

        self.data = None
        self.folder = None
        self.loader = None
        self._analysis_window = None
        self._baseline_window = None
        self._baseline_loader = None
        self._baseline_data = None     # baseline folder data (overlay and/or subtraction)
        self._original_data = None     # raw data while a baseline is in use
        self._baseline_roi = None
        self._baseline_params = None   # what was subtracted (None = nothing)
        self._calib_confirmed = False
        self.coord_label = None
        self._updating = False
        self.cbar = None
        self._current_mesh = None
        self._last_axis_mode = None
        self._peak_selection_active = False
        self._peak_selection_start = None
        self._peak_fit_lines = []
        self._peak_fits = []      # (side, a, b, label, context): redrawn after every update
        self._peak_current_profile = None

        self._cache_writer = CacheWriter()
        self.watch_timer = QTimer(self)
        self.watch_timer.setInterval(30_000)
        self.watch_timer.timeout.connect(self._poll_folder)
        self.last_file_list = []

        self._setup_ui()

        last = GLOBAL_SETTINGS.get("ui", {}).get("last_folder", "")
        if last and os.path.exists(last):
            self._start_loading(last)
            if GLOBAL_SETTINGS.get("ui", {}).get("auto_watch", False):
                self.watch_checkbox.setChecked(True)

    # ------------------------------------------------------------------ UI
    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        left = QWidget()
        left.setLayout(self._create_left_panel())
        layout.addWidget(_scrolled(left), 2)
        layout.addLayout(self._create_right_panel(), 5)

    def _create_left_panel(self):
        v = QVBoxLayout()
        self.btn_load = QPushButton("Load Folder")
        self.btn_load.clicked.connect(self._dlg_load)
        v.addWidget(self.btn_load)
        self.pbar = QProgressBar()
        v.addWidget(self.pbar)
        self.progress_label = QLabel("Idle")
        self.progress_label.setWordWrap(True)
        v.addWidget(self.progress_label)
        self.watch_checkbox = QCheckBox("Auto watch folder (30s)")
        self.watch_checkbox.stateChanged.connect(self._toggle_watch)
        v.addWidget(self.watch_checkbox)

        self.btn_analyze = QPushButton("Advanced Analysis")
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.clicked.connect(self.open_analysis)
        v.addWidget(self.btn_analyze)
        self.btn_export_pdf = QPushButton("Export Plot as PDF")
        self.btn_export_pdf.setEnabled(False)
        self.btn_export_pdf.clicked.connect(lambda: self._export_plot_to_pdf())
        v.addWidget(self.btn_export_pdf)
        self.btn_load_baseline = QPushButton("Load Baseline")
        self.btn_load_baseline.setEnabled(False)
        self.btn_load_baseline.clicked.connect(lambda: self._load_baseline())
        v.addWidget(self.btn_load_baseline)
        self.btn_reset_baseline = QPushButton("Reset Baseline Subtraction")
        self.btn_reset_baseline.setEnabled(False)
        self.btn_reset_baseline.clicked.connect(self._reset_baseline)
        v.addWidget(self.btn_reset_baseline)
        v.addSpacing(12)

        display_group = QGroupBox("Display")
        dg = QVBoxLayout()
        self.set_combo = QComboBox()
        self.set_combo.addItems([SET_LABELS[k] for k in SET_KEYS])
        vs = GLOBAL_SETTINGS["ui"].get("viewer_set", "tot")
        self.set_combo.setCurrentIndex(SET_KEYS.index(vs) if vs in SET_KEYS else 0)
        self.set_combo.setToolTip("Pump on and pump off come from TOF_n.dat, on − off from XUV_n.dat")
        self.set_combo.currentIndexChanged.connect(self._on_set_changed)
        dg.addWidget(QLabel("Data set:"))
        dg.addWidget(self.set_combo)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Averaging (Analog)", "Counting"])
        self.mode_combo.currentIndexChanged.connect(self.update_plot)
        dg.addWidget(QLabel("Channel:"))
        dg.addWidget(self.mode_combo)
        self.chk_invert = QCheckBox("Invert sign of the plot")
        self.chk_invert.setToolTip("Multiplies the displayed data by −1: map, profiles, peak fits and PDF export.\n"
                                   "By default AVG is shown negated (the analog signal is negative) and CNT as is.")
        self.chk_invert.setChecked(bool(GLOBAL_SETTINGS["ui"].get("invert_sign", False)))
        self.chk_invert.stateChanged.connect(self._on_invert_changed)
        dg.addWidget(self.chk_invert)
        self.chk_calibrate = QCheckBox("Energy axis")
        self.chk_calibrate.stateChanged.connect(self._on_axis_controls_changed)
        dg.addWidget(self.chk_calibrate)
        self.calib_combo = QComboBox()
        self.calib_combo.addItems(["TOF", "KE", "BE"])
        self.calib_combo.currentIndexChanged.connect(self._on_axis_controls_changed)
        dg.addWidget(QLabel("Axis:"))
        dg.addWidget(self.calib_combo)
        self.calib_label = QLabel("")
        self.calib_label.setStyleSheet("QLabel { color:#333; font-size:11px; }")
        self.calib_label.setWordWrap(True)
        dg.addWidget(self.calib_label)
        self.btn_calib = QPushButton("Energy calibration…")
        self.btn_calib.setToolTip("Photon energy, TOF offset, work function, flight length, Jacobian")
        self.btn_calib.clicked.connect(lambda: self.open_calibration())
        dg.addWidget(self.btn_calib)
        self._update_calib_label()
        self.cmap_combo = QComboBox()
        cmap_list = GLOBAL_SETTINGS["ui"]["colormaps"]
        self.cmap_combo.addItems(cmap_list)
        current_cmap = self._viewer_cfg().get("cmap", "viridis")
        if current_cmap in cmap_list:
            self.cmap_combo.setCurrentText(current_cmap)
        self.cmap_combo.currentIndexChanged.connect(self._on_cmap_changed)
        dg.addWidget(QLabel("Colormap:"))
        dg.addWidget(self.cmap_combo)
        display_group.setLayout(dg)
        v.addWidget(display_group)

        limits = QGroupBox("Plot Limits")
        lg = QGridLayout()
        self.spin_xmin = QDoubleSpinBox()
        self.spin_xmax = QDoubleSpinBox()
        for s in (self.spin_xmin, self.spin_xmax):
            s.setDecimals(2)
            s.setRange(-1e12, 1e12)
            s.setKeyboardTracking(False)
            s.editingFinished.connect(self._apply_limits)
        self.spin_ymin = QSpinBox()
        self.spin_ymax = QSpinBox()
        for s in (self.spin_ymin, self.spin_ymax):
            s.setRange(0, 10**8)
            s.setKeyboardTracking(False)
            s.editingFinished.connect(self._apply_limits)
        self.spin_cmin = QDoubleSpinBox()
        self.spin_cmax = QDoubleSpinBox()
        for s in (self.spin_cmin, self.spin_cmax):
            s.setDecimals(3)
            s.setRange(-1e12, 1e12)
            s.setSingleStep(0.01)
            s.setKeyboardTracking(False)
            s.editingFinished.connect(self._apply_color_limits)
        for row, (lab, s) in enumerate([("X min:", self.spin_xmin), ("X max:", self.spin_xmax),
                                        ("Y min (file):", self.spin_ymin), ("Y max (file, excl.):", self.spin_ymax),
                                        ("Color min:", self.spin_cmin), ("Color max:", self.spin_cmax)]):
            lg.addWidget(QLabel(lab), row, 0)
            lg.addWidget(s, row, 1)
        self.chk_follow = QCheckBox("Show new files as they arrive")
        self.chk_follow.setToolTip("While ticked, Y max moves to the newest file whenever the auto-watch adds files.\n"
                                   "Ticked when you set Y max to the last file, unticked when you set it lower.")
        self.chk_follow.setChecked(True)
        self.chk_follow.stateChanged.connect(self._on_follow_changed)
        lg.addWidget(self.chk_follow, 6, 0, 1, 2)
        limits.setLayout(lg)
        v.addWidget(limits)

        peak_group = QGroupBox("Peak Analysis (Profiles)")
        peak_layout = QVBoxLayout()
        peak_info = QLabel("Enable selection, then click and drag on the top or right profile to fit a "
                           "Gaussian to that range. The fit uses exactly the profile shown (same sign, "
                           "rows, columns and Jacobian).")
        peak_info.setWordWrap(True)
        peak_info.setStyleSheet("QLabel { color: #666; font-size: 10px; }")
        peak_layout.addWidget(peak_info)
        self.btn_enable_peak = QPushButton("Enable Peak Selection")
        self.btn_enable_peak.setCheckable(True)
        self.btn_enable_peak.setEnabled(False)
        self.btn_enable_peak.clicked.connect(self._toggle_peak_selection)
        peak_layout.addWidget(self.btn_enable_peak)
        self.peak_result_label = QLabel("FWHM: ---")
        self.peak_result_label.setStyleSheet("QLabel { font-family: monospace; padding: 5px; "
                                             "background-color: #f0f0f0; border: 1px solid #d0d0d0; }")
        self.peak_result_label.setWordWrap(True)
        peak_layout.addWidget(self.peak_result_label)
        self.btn_clear_peaks = QPushButton("Clear Peak Fits")
        self.btn_clear_peaks.clicked.connect(self._clear_peak_fits)
        self.btn_clear_peaks.setEnabled(False)
        peak_layout.addWidget(self.btn_clear_peaks)
        peak_group.setLayout(peak_layout)
        v.addWidget(peak_group)
        v.addStretch()
        return v

    def _create_right_panel(self):
        v = QVBoxLayout()
        self.coord_label = QLabel("X: --- | Y: ---")
        self.coord_label.setStyleSheet("QLabel { font-family: monospace; padding: 2px 5px; "
                                       "background-color: #f0f0f0; border: 1px solid #d0d0d0; }")
        self.coord_label.setMaximumHeight(25)
        v.addWidget(self.coord_label)
        # Embedded figure: a plain Figure, not plt.figure (pyplot would keep its own copy alive)
        self.figure = Figure(figsize=(10, 8), dpi=100)
        self.gs = GridSpec(2, 2, figure=self.figure, width_ratios=[8, 2], height_ratios=[2, 8],
                           wspace=0.0, hspace=0.0)
        self.ax_hprof = self.figure.add_subplot(self.gs[0, 0])
        self.ax_main = self.figure.add_subplot(self.gs[1, 0], sharex=self.ax_hprof)
        self.ax_vprof = self.figure.add_subplot(self.gs[1, 1], sharey=self.ax_main)
        self.ax_cbar = self.figure.add_subplot(self.gs[0, 1])
        plt.setp(self.ax_hprof.get_xticklabels(), visible=False)
        plt.setp(self.ax_vprof.get_yticklabels(), visible=False)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.mpl_connect('motion_notify_event', self._on_mouse_move)
        self.canvas.mpl_connect('button_press_event', self._on_canvas_click)
        self.canvas.mpl_connect('button_release_event', self._on_canvas_release)
        v.addWidget(self.canvas)
        return v

    # ------------------------------------------------------------ data sets
    def _set_key(self):
        return SET_KEYS[self.set_combo.currentIndex()]

    def _cur(self):
        """The displayed data set: {'analog': files x TOF, 'counting': files x TOF}."""
        return self.data["sets"][self._set_key()]

    def _viewer_cfg(self):
        key = f"Viewer {SET_KEYS[self.set_combo.currentIndex()]}" if hasattr(self, "set_combo") else "Viewer tot"
        return GLOBAL_SETTINGS["plots"].setdefault(key, {"cmap": "viridis", "vmin": 0.0, "vmax": 0.4})

    def _on_set_changed(self, *_):
        """Each data set keeps its own colormap and colour limits."""
        GLOBAL_SETTINGS["ui"]["viewer_set"] = self._set_key()
        save_settings(GLOBAL_SETTINGS)
        cfg = self._viewer_cfg()
        for w, v in ((self.cmap_combo, None), (self.spin_cmin, cfg.get("vmin", 0.0)), (self.spin_cmax, cfg.get("vmax", 0.4))):
            w.blockSignals(True)
            if v is None:
                w.setCurrentText(cfg.get("cmap", "viridis"))
            else:
                w.setValue(_safe_float(v))
            w.blockSignals(False)
        self.update_plot()

    # ------------------------------------------------------- energy axis
    def _axis_mode(self):
        return self.calib_combo.currentText() if self.chk_calibrate.isChecked() else "TOF"

    def _axis_unit(self):
        return "ns" if self._axis_mode() == "TOF" else "eV"

    def _compute_axis(self, tof):
        cal = CalibrationConstants()
        mode = self._axis_mode()
        if mode == "KE":
            return tof_to_ke(tof, cal)
        if mode == "BE":
            return tof_to_binding_energy(tof, cal.PHOTON_ENERGY_EV, cal)
        return np.asarray(tof, dtype=float)

    def _update_calib_label(self):
        self.calib_label.setText(calibration_summary())

    def open_calibration(self, values=None):
        """Pop-up for the energy calibration; `values` (dialog keys) applies them without asking."""
        if values is None:
            dlg = make_calibration_dialog(self)
            if dlg.exec_() != QDialog.Accepted:
                return False
            values = dlg.values()
        calibration_from_values(values)
        self._calib_confirmed = True
        self._update_calib_label()
        self._axis_mode_changed(force=True)
        self.update_plot()
        self._refresh_analysis_energy()
        return True

    def _on_axis_controls_changed(self, *_):
        # The first switch to an energy axis asks for the calibration (once per session)
        if self._axis_mode() != "TOF" and not self._calib_confirmed:
            self._calib_confirmed = True  # ask once, even if the pop-up is cancelled
            self.open_calibration()
        self._axis_mode_changed(force=False)
        self.update_plot()

    def _reset_x_limits_to_axis(self, axis):
        axis = np.asarray(axis, dtype=float)
        axis = axis[np.isfinite(axis)]
        if axis.size == 0:
            return
        xmin, xmax = float(np.min(axis)), float(np.max(axis))
        # Samples just after the TOF offset have absurd energies (~1e6 eV), so start
        # KE at most at hv and BE at least at -5 eV; the boxes can still be typed freely.
        mode = self._axis_mode()
        hv = CalibrationConstants().PHOTON_ENERGY_EV
        if mode == "KE" and xmin < hv:
            xmax = min(xmax, hv)
        elif mode == "BE" and xmax > -5.0:
            xmin = max(xmin, -5.0)
        if xmin == xmax:
            xmax = xmin + 1.0
        for s, val in ((self.spin_xmin, xmin), (self.spin_xmax, xmax)):
            s.blockSignals(True)
            s.setValue(val)
            s.blockSignals(False)

    def _axis_mode_changed(self, force=False):
        if not self.data:
            return
        mode = self._axis_mode()
        if force or (mode != self._last_axis_mode):
            self._last_axis_mode = mode
            self._reset_x_limits_to_axis(self._compute_axis(self.data["tof"]))

    def _refresh_analysis_energy(self):
        """Redraw the analysis window's BE map after a calibration change."""
        if self._analysis_window is not None and self._analysis_window.isVisible():
            self._analysis_window.refresh_energy_axis()

    # ------------------------------------------------------ colours/limits
    def _apply_color_limits(self):
        cfg = self._viewer_cfg()
        cfg["vmin"], cfg["vmax"] = self.spin_cmin.value(), self.spin_cmax.value()
        save_settings(GLOBAL_SETTINGS)
        mesh = self._current_mesh
        if mesh is not None:
            mesh.set_clim(cfg["vmin"], cfg["vmax"])
            self.canvas.draw_idle()
        else:
            self.update_plot()

    def _n_loaded(self):
        d = self.data
        return int(d["sets"]["tot"]["analog"].shape[0] if "sets" in d else d["analog"].shape[0])

    def _apply_limits(self):
        if self.data:
            # Y max at (or past) the last file means: keep showing new files
            self.chk_follow.blockSignals(True)
            self.chk_follow.setChecked(self.spin_ymax.value() >= self._n_loaded())
            self.chk_follow.blockSignals(False)
        if not self._updating:
            self.update_plot()

    def _on_follow_changed(self, *_):
        if self.chk_follow.isChecked() and self.data:
            self.spin_ymax.blockSignals(True)
            self.spin_ymax.setValue(self._n_loaded())
            self.spin_ymax.blockSignals(False)
            self.update_plot()

    def _on_cmap_changed(self):
        self._viewer_cfg()["cmap"] = self.cmap_combo.currentText()
        save_settings(GLOBAL_SETTINGS)
        self.update_plot()

    # ------------------------------------------------------------- loading
    def _dlg_load(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder:
            self._start_loading(folder)

    def _start_loading(self, folder):
        if self.loader is not None and self.loader.isRunning():
            self.progress_label.setText("Still loading the previous folder; try again in a moment.")
            return
        GLOBAL_SETTINGS["ui"]["last_folder"] = folder
        save_settings(GLOBAL_SETTINGS)
        self.folder = folder
        self.pbar.setValue(0)
        self.progress_label.setText("Loading files...")
        self.btn_load.setEnabled(False)
        self.btn_analyze.setEnabled(False)
        self.loader = FastLoader(folder)
        self.loader.progress.connect(lambda p: self.pbar.setValue(int(p * 0.5)))
        self.loader.finished.connect(self._on_loaded)
        self.loader.start()

    def _clear_baseline_state(self):
        self._baseline_data = None
        self._original_data = None
        self._baseline_roi = None
        self._baseline_params = None
        self.btn_reset_baseline.setEnabled(False)
        if self._baseline_window is not None:
            self._baseline_window.close()
            self._baseline_window = None

    def _on_loaded(self, data):
        self.btn_load.setEnabled(True)
        if "error" in data:
            QMessageBox.critical(self, "Error", data["error"])
            self.pbar.setValue(0)
            self.progress_label.setText("Error")
            return
        # a baseline belonged to the previous data set
        self._clear_baseline_state()
        self.data = data
        aw = self._analysis_window
        if aw is not None and aw.data is not data and aw.isVisible():
            aw.data_changed(f"the main window now shows {os.path.basename(self.folder)}; this analysis is of "
                            f"{os.path.basename(aw.folder)}")
        for b in (self.btn_analyze, self.btn_export_pdf, self.btn_load_baseline, self.btn_enable_peak):
            b.setEnabled(True)
        self._init_spinboxes()
        self._axis_mode_changed(force=True)
        self.pbar.setValue(50)
        self.progress_label.setText("Loaded, rendering...")
        self.update_plot()

        files_on_disk = list_tof_files(self.folder)
        n_mem = n_files_of(self.data)
        self.last_file_list = files_on_disk[:n_mem]
        msg = f"{n_mem} steps" + (" (from cache)" if data.get("cached") else "")
        if not data.get("sub_from_xuv", True):
            msg += "; some XUV files missing, on − off computed from TOF files"
        # averaging-mode files have no counting columns
        cnt_item = self.mode_combo.model().item(1)
        cnt_item.setEnabled(bool(data.get("has_counting", True)))
        if not data.get("has_counting", True):
            self.mode_combo.setCurrentIndex(0)
            msg += "; averaging mode (no counting data)"
        if data.get("stopped_at"):
            name, why = data["stopped_at"]
            msg += f"; stopped at {name}: {why}"
            if not self.watch_checkbox.isChecked():
                msg += " (tick 'Auto watch' to add it and later files automatically)"
        self.progress_label.setText(msg)
        if data.get("cached") and len(files_on_disk) > n_mem:
            # bring the cache up to date with files written since it was saved
            self._append_new_files(files_on_disk[n_mem:])

    def _init_spinboxes(self):
        spins = [self.spin_xmin, self.spin_xmax, self.spin_ymin, self.spin_ymax, self.spin_cmin, self.spin_cmax]
        for s in spins:
            s.blockSignals(True)
        tof = self.data["tof"]
        self.spin_xmin.setValue(float(np.nanmin(tof)))
        self.spin_xmax.setValue(float(np.nanmax(tof)))
        self.spin_ymin.setValue(0)
        self.spin_ymax.setValue(n_files_of(self.data))
        cfg = self._viewer_cfg()
        self.spin_cmin.setValue(_safe_float(cfg.get("vmin", 0.0)))
        self.spin_cmax.setValue(_safe_float(cfg.get("vmax", 0.4)))
        for s in spins:
            s.blockSignals(False)
        self.chk_follow.blockSignals(True)
        self.chk_follow.setChecked(True)
        self.chk_follow.blockSignals(False)

    def _toggle_watch(self, state):
        enabled = (state == Qt.Checked)
        GLOBAL_SETTINGS["ui"]["auto_watch"] = bool(enabled)
        save_settings(GLOBAL_SETTINGS)
        if enabled:
            self.watch_timer.start()
            self._poll_folder()  # check at once, not only after the first interval
        else:
            self.watch_timer.stop()

    def _poll_folder(self):
        if not self.folder or not self.data or (self.loader is not None and self.loader.isRunning()):
            return
        cur = list_tof_files(self.folder)
        if not cur:
            return
        known = set(self.last_file_list)
        if known - set(cur):
            logger.info("Files were removed from the folder; full reload")
            cache = os.path.join(self.folder, CACHE_NAME)
            self._cache_writer.wait()
            if os.path.exists(cache):
                os.remove(cache)
            self._start_loading(self.folder)
            return
        new_files = [f for f in cur if f not in known]
        if new_files:
            logger.info(f"New files detected: {len(new_files)}")
            self._append_new_files(new_files)

    def _extract_file_number(self, filepath):
        return file_number(filepath)

    def _subtract_baseline_rows(self, rows, first_index):
        """Apply the active baseline subtraction to {set: {channel: rows}} starting at file `first_index`."""
        bp = self._baseline_params
        if bp is None:
            return rows
        out = {sk: {ch: np.array(rows[sk][ch], dtype=float, copy=True) for ch in CHANNELS} for sk in SET_KEYS}
        for sk in SET_KEYS:
            for ch in CHANNELS:
                if bp["file_by_file"]:
                    b = bp["baseline_sets"][sk][ch]
                    for i in range(out[sk][ch].shape[0]):
                        if first_index + i < b.shape[0]:
                            out[sk][ch][i] -= b[first_index + i]
                else:
                    out[sk][ch] -= bp["avg"][sk][ch]
        return out

    def _append_new_files(self, new_file_paths):
        """Read new steps (TOF + XUV) and append them in number order, stopping at the first unfinished one."""
        if not self.data:
            self._start_loading(self.folder)
            return
        n_tof = np.asarray(self.data["tof"]).size
        n_have = n_files_of(self.data)
        expected = file_number(self.last_file_list[-1]) + 1 if self.last_file_list else 0
        new, n_on, n_off, added, waiting = empty_sets(), [], [], [], None
        newest = max(new_file_paths, key=file_number)
        for fpath in sorted(new_file_paths, key=file_number):
            if file_number(fpath) != expected:
                waiting = (fpath, f"TOF_{expected}.dat is missing")
                break
            if not all(file_settled(p, fpath == newest) for p in companion_files(fpath)):
                waiting = (fpath, "was written less than 2 s ago")
                break
            try:
                step = read_chopper_step(fpath, n_tof)
            except Exception as e:
                waiting = (fpath, str(e))
                break
            if step["has_counting"] != self.data.get("has_counting", True):
                waiting = (fpath, "switches between counting and averaging mode")
                break
            if not step["sub_from_xuv"] and self.data.get("sub_from_xuv", True):
                # the XUV file is written right after the TOF file: wait for it
                waiting = (fpath, "its XUV file is not there yet")
                break
            for (sk, ch), v in step["vals"].items():
                new[sk][ch].append(v)
            n_on.append(step["n_on"])
            n_off.append(step["n_off"])
            added.append(fpath)
            expected += 1
        if waiting:
            logger.info(f"Waiting for {os.path.basename(waiting[0])}: {waiting[1]}; will retry")
        if not added:
            return
        new = {sk: {ch: np.vstack(new[sk][ch]) for ch in CHANNELS} for sk in SET_KEYS}
        if self._original_data is not None:
            for sk in SET_KEYS:
                for ch in CHANNELS:
                    self._original_data[sk][ch] = np.vstack([self._original_data[sk][ch], new[sk][ch]])
        sub = self._subtract_baseline_rows(new, n_have)
        for sk in SET_KEYS:
            for ch in CHANNELS:
                self.data["sets"][sk][ch] = np.vstack([self.data["sets"][sk][ch], sub[sk][ch]])
        self.data["n_on"] = np.r_[self.data["n_on"], n_on]
        self.data["n_off"] = np.r_[self.data["n_off"], n_off]
        # the cache always holds the raw data, never a baseline-subtracted state
        save_chopper_cache(self.folder, self.data, self._original_data, writer=self._cache_writer)
        self.last_file_list = list(self.last_file_list) + added

        n_files = n_files_of(self.data)
        if self.chk_follow.isChecked():  # the view shows the newest file: extend it
            self.spin_ymax.blockSignals(True)
            self.spin_ymax.setValue(n_files)
            self.spin_ymax.blockSignals(False)
        self.update_plot()
        self._notify_analysis()
        self.progress_label.setText(f"{n_files} steps (+{len(added)})" +
                                    (f"; waiting for {os.path.basename(waiting[0])}" if waiting else ""))
        logger.info(f"Appended {len(added)} new steps")

    def _view_geometry(self):
        """Everything that defines the displayed map: axis, columns, rows, sign, Jacobian.

        Used by the viewer, both peak fits and the PDF export, so they always agree.
        """
        tof = np.asarray(self.data["tof"], dtype=float)
        axis = self._compute_axis(tof)
        finite = np.isfinite(axis)
        x0, x1 = sorted((self.spin_xmin.value(), self.spin_xmax.value()))
        idx_x = np.where(finite & (axis >= x0) & (axis <= x1))[0]
        if idx_x.size < 2:
            idx_x = np.where(finite)[0]
        n_files = n_files_of(self.data)
        ymin = max(0, int(self.spin_ymin.value()))
        ymax = min(n_files, int(self.spin_ymax.value()))
        if ymin >= ymax:
            return None
        mode = self.mode_combo.currentIndex()
        cal = CalibrationConstants()
        fac = None
        if self._axis_mode() != "TOF" and cal.JACOBIAN:
            fac = energy_density_factor(tof[idx_x], cal)
        return dict(idx_x=idx_x, x=axis[idx_x], ymin=ymin, ymax=ymax, mode=mode,
                    sign=(-1.0 if mode == 0 else 1.0) * (-1.0 if self.chk_invert.isChecked() else 1.0),
                    fac=fac, key="analog" if mode == 0 else "counting")

    @staticmethod
    def _view_data(arr, g, rows=None):
        rows = slice(g["ymin"], g["ymax"]) if rows is None else rows
        d = np.asarray(arr)[rows][:, g["idx_x"]] * g["sign"]
        if g["fac"] is not None:
            d = d * g["fac"][None, :]
        return d

    def _on_invert_changed(self, *_):
        GLOBAL_SETTINGS["ui"]["invert_sign"] = self.chk_invert.isChecked()
        save_settings(GLOBAL_SETTINGS)
        self.update_plot()

    def _sign_note(self):
        return " (sign inverted)" if self.chk_invert.isChecked() else ""

    def _intensity_unit(self, g):
        return "per eV" if g["fac"] is not None else ""

    def update_plot(self):
        if not self.data or self._updating:
            return
        self._updating = True
        try:
            self.pbar.setValue(85)
            g = self._view_geometry()
            if g is None:
                self.progress_label.setText("Y min must be smaller than Y max.")
                return
            view = self._view_data(self._cur()[g["key"]], g)
            x = g["x"]
            y_centers = np.arange(g["ymin"], g["ymax"])
            xr, shown = reduce_columns(x, view)
            cfg = self._viewer_cfg()
            self.ax_main.clear()
            self._current_mesh = self.ax_main.pcolormesh(
                xr, y_centers, normalise_max_abs(shown), cmap=cfg.get("cmap", "viridis"),
                vmin=_safe_float(cfg.get("vmin", 0.0)), vmax=_safe_float(cfg.get("vmax", 0.4)), shading="auto")
            self.ax_main.set_xlim(float(np.min(x)), float(np.max(x)))
            self.ax_main.set_ylim(g["ymin"], g["ymax"])

            # profiles at full resolution, from exactly the data in the map
            self.ax_hprof.clear()
            self.ax_vprof.clear()
            plt.setp(self.ax_hprof.get_xticklabels(), visible=False)
            plt.setp(self.ax_vprof.get_yticklabels(), visible=False)
            self.ax_hprof.plot(x, view.mean(axis=0), "k-", lw=0.5, label="Current")
            if self._baseline_data is not None and self._original_data is not None:
                orig = self._view_data(self._original_data[self._set_key()][g["key"]], g)
                self.ax_hprof.plot(x, orig.mean(axis=0), "r-", lw=0.5, alpha=0.7, label="Original")
                base = self._baseline_data["sets"][self._set_key()][g["key"]]
                r0, r1 = self._baseline_roi if self._baseline_roi else (g["ymin"], g["ymax"])
                r0, r1 = max(0, r0), min(base.shape[0], r1)
                if r1 > r0:
                    b = self._view_data(base, g, rows=slice(r0, r1))
                    self.ax_hprof.plot(x, b.mean(axis=0), "b-", lw=0.5, alpha=0.7, label="Baseline")
                self.ax_hprof.legend(loc="upper right", fontsize=8)
            self.ax_hprof.set_xlim(float(np.min(x)), float(np.max(x)))
            self.ax_hprof.set_ylabel(self._intensity_unit(g), fontsize=8)
            self.ax_vprof.plot(view.mean(axis=1), y_centers, "k-", lw=0.5)
            self.ax_vprof.set_ylim(g["ymin"], g["ymax"])
            self.ax_main.set_xlabel({"TOF": "TOF (ns)", "KE": "KE (eV)", "BE": "BE (eV)"}[self._axis_mode()])
            self.ax_main.set_ylabel("File Index")
            self.ax_cbar.cla()
            self.cbar = self.figure.colorbar(self._current_mesh, cax=self.ax_cbar)
            self.cbar.set_label(("norm. " + self._intensity_unit(g)).strip() + self._sign_note(), fontsize=8)
            self._peak_fit_lines = []      # the axes were cleared
            self._draw_peak_fits(draw=False)
            self.canvas.draw_idle()
            self.pbar.setValue(100)
        finally:
            self._updating = False

    # ----------------------------------------------------------- peak fits
    def _toggle_peak_selection(self, checked):
        self._peak_selection_active = checked
        self.btn_enable_peak.setText("Disable Peak Selection" if checked else "Enable Peak Selection")
        self.progress_label.setText("Peak mode: drag on a profile" if checked else "Idle")

    def _clear_peak_fits(self):
        for line in self._peak_fit_lines:
            try:
                line.remove()
            except Exception:
                pass
        self._peak_fit_lines = []
        self._peak_fits = []
        self.peak_result_label.setText("FWHM: ---")
        self.btn_clear_peaks.setEnabled(False)
        self.update_plot()  # redraw the profiles (and their legends) without the fits

    def _fit_context(self):
        """What a fit was made on; a fit is only redrawn while this is unchanged."""
        return (self._axis_mode(), self.mode_combo.currentIndex(), self.chk_invert.isChecked(),
                calibration_summary() if self._axis_mode() != "TOF" else "",
                self._set_key() if hasattr(self, "set_combo") else None)

    def _draw_peak_fits(self, draw=True):
        """Draw the stored Gaussian fits (they used to vanish at every live update)."""
        for line in self._peak_fit_lines:
            try:
                line.remove()
            except Exception:
                pass
        self._peak_fit_lines = []
        ctx = self._fit_context()
        kept = [f for f in self._peak_fits if f[4] == ctx]
        if len(kept) < len(self._peak_fits):  # axis, channel or data set changed: the fits no longer apply
            self._peak_fits = kept
            if not kept:
                self.peak_result_label.setText("FWHM: ---")
                self.btn_clear_peaks.setEnabled(False)
        for side, a, b, label, _ in kept:
            if side == "h":
                line, = self.ax_hprof.plot(a, b, "r-", linewidth=2, label=label)
                self.ax_hprof.legend(fontsize=8)
            else:
                line, = self.ax_vprof.plot(b, a, "r-", linewidth=2, label=label)
                self.ax_vprof.legend(fontsize=8)
            self._peak_fit_lines.append(line)
        if draw:
            self.canvas.draw_idle()

    def _on_canvas_click(self, event):
        if not self._peak_selection_active or event.button != 1 or event.xdata is None:
            return
        if event.inaxes == self.ax_hprof:
            self._peak_selection_start = event.xdata
            self._peak_current_profile = 'horizontal'
        elif event.inaxes == self.ax_vprof:
            self._peak_selection_start = event.ydata
            self._peak_current_profile = 'vertical'

    def _on_canvas_release(self, event):
        if not self._peak_selection_active or event.button != 1:
            return
        if self._peak_selection_start is None or self._peak_current_profile is None:
            return
        if self._peak_current_profile == 'horizontal' and event.inaxes == self.ax_hprof and event.xdata is not None:
            lo, hi = sorted((self._peak_selection_start, event.xdata))
            self._fit_horizontal_peak(lo, hi)
        elif self._peak_current_profile == 'vertical' and event.inaxes == self.ax_vprof and event.ydata is not None:
            lo, hi = sorted((self._peak_selection_start, event.ydata))
            self._fit_vertical_peak(lo, hi)
        self._peak_selection_start = None
        self._peak_current_profile = None

    @staticmethod
    def _gauss_fit(x, y):
        k = int(np.argmax(y))
        p0 = [float(np.max(y) - np.min(y)), float(x[k]), float(np.ptp(x)) / 4 or 1.0, float(np.min(y))]
        popt, pcov = curve_fit(gaussian_profile, x, y, p0=p0, maxfev=5000)
        return popt, np.sqrt(np.abs(np.diag(pcov)))

    def _fit_horizontal_peak(self, x_min, x_max):
        """Gaussian fit to the top profile (the mean over the displayed files)."""
        if not self.data:
            return
        g = self._view_geometry()
        if g is None:
            return
        mask = (g["x"] >= x_min) & (g["x"] <= x_max)
        if mask.sum() < 4:
            QMessageBox.warning(self, "Insufficient Data", "Select a wider region (at least 4 points).")
            return
        view = self._view_data(self._cur()[g["key"]], g)
        x_data, y_data = g["x"][mask], view[:, mask].mean(axis=0)
        unit = self._axis_unit()
        try:
            (amp, center, sigma, offset), perr = self._gauss_fit(x_data, y_data)
            fwhm, fwhm_err = calculate_fwhm(abs(sigma)), calculate_fwhm(perr[2])
            x_fit = np.linspace(x_data.min(), x_data.max(), 200)
            self._peak_fits.append(("h", x_fit, gaussian_profile(x_fit, amp, center, sigma, offset),
                                    f'FWHM={fwhm:.3g} {unit}', self._fit_context()))
            self._draw_peak_fits(draw=False)
            self.peak_result_label.setText(f"Top profile:\nFWHM: {fwhm:.4g} ± {fwhm_err:.2g} {unit}\n"
                                           f"Center: {center:.4g} ± {perr[1]:.2g} {unit}\nAmplitude: {amp:.3e}")
            logger.info(f"Top profile peak: center {center:.4f} {unit}, FWHM {fwhm:.4f} ± {fwhm_err:.4f} {unit}")
            self.btn_clear_peaks.setEnabled(True)
            self.canvas.draw_idle()
        except Exception as e:
            logger.warning(f"Horizontal peak fitting failed: {e}")
            QMessageBox.warning(self, "Fit Failed", f"Could not fit peak:\n{e}")

    def _fit_vertical_peak(self, y_min, y_max):
        """Gaussian fit to the right profile (the mean over the displayed x range)."""
        if not self.data:
            return
        g = self._view_geometry()
        if g is None:
            return
        a = max(g["ymin"], int(np.ceil(y_min)))
        b = min(g["ymax"], int(np.floor(y_max)) + 1)
        if b - a < 4:
            QMessageBox.warning(self, "Insufficient Data", "Select a wider region (at least 4 files).")
            return
        view = self._view_data(self._cur()[g["key"]], g, rows=slice(a, b))
        prof, files = view.mean(axis=1), np.arange(a, b, dtype=float)
        try:
            (amp, center, sigma, offset), perr = self._gauss_fit(files, prof)
            fwhm, fwhm_err = calculate_fwhm(abs(sigma)), calculate_fwhm(perr[2])
            y_fit = np.linspace(files.min(), files.max(), 200)
            self._peak_fits.append(("v", y_fit, gaussian_profile(y_fit, amp, center, sigma, offset),
                                    f'FWHM={fwhm:.1f} files', self._fit_context()))
            self._draw_peak_fits(draw=False)
            self.peak_result_label.setText(f"Right profile:\nFWHM: {fwhm:.1f} ± {fwhm_err:.1f} files\n"
                                           f"Center: {center:.1f} (file index)\nAmplitude: {amp:.3e}")
            self.btn_clear_peaks.setEnabled(True)
            self.canvas.draw_idle()
        except Exception as e:
            logger.warning(f"Vertical peak fitting failed: {e}")
            QMessageBox.warning(self, "Fit Failed", f"Could not fit peak:\n{e}")

    def _on_mouse_move(self, event):
        if event.xdata is None or event.ydata is None:
            self.coord_label.setText("X: --- | Y: ---")
            return
        mode = self._axis_mode()
        xl = f"TOF: {event.xdata:.2f} ns" if mode == "TOF" else f"{mode}: {event.xdata:.3f} eV"
        if event.inaxes == self.ax_main:
            n = int(round(event.ydata))
            shots = ""
            if self.data is not None and 0 <= n < len(self.data.get("n_on", [])) and np.isfinite(self.data["n_on"][n]):
                shots = f" (shots on/off {self.data['n_on'][n]:.0f}/{self.data['n_off'][n]:.0f})"
            self.coord_label.setText(f"{xl} | File: {n}{shots}")
        elif event.inaxes == self.ax_hprof:
            self.coord_label.setText(f"{xl} | Intensity: {event.ydata:.3e}")
        elif event.inaxes == self.ax_vprof:
            self.coord_label.setText(f"Intensity: {event.xdata:.3e} | File: {int(round(event.ydata))}")
        else:
            self.coord_label.setText("X: --- | Y: ---")

    # ------------------------------------------------------------ analysis
    def _notify_analysis(self, reason=None):
        w = self._analysis_window
        if w is not None and w.data is self.data:
            w.data_changed(reason)

    def open_analysis(self):
        if not self.data:
            QMessageBox.information(self, "No data", "Load a folder first")
            return
        w = self._analysis_window
        if w is not None and w.folder == self.folder and w.data is self.data:
            w.show()
            w.activateWindow()
            w.raise_()
            return
        if w is not None:
            w.close()  # another folder was loaded since; the old window held the old data
        self._analysis_window = AnalysisWindow(self.folder, self.data, main_window=self)
        self._analysis_window.show()

    # -------------------------------------------------------------- export
    def _export_plot_to_pdf(self, filename=None):
        """The viewer map with axes swapped (file index horizontal), with the same data as on screen."""
        if not self.data:
            QMessageBox.warning(self, "No Data", "Load data before exporting")
            return
        if filename is None:
            folder_name = os.path.basename(self.folder) if self.folder else "tof_plot"
            filename, _ = QFileDialog.getSaveFileName(self, "Export Plot as PDF",
                                                      f"{folder_name}_viewer-flipped.pdf", "PDF Files (*.pdf)")
            if not filename:
                return
        g = self._view_geometry()
        if g is None:
            QMessageBox.warning(self, "Invalid limits", "Y min must be smaller than Y max.")
            return
        view = self._view_data(self._cur()[g["key"]], g)
        x = g["x"]
        y_centers = np.arange(g["ymin"], g["ymax"])
        xr, shown = reduce_columns(x, view)
        cfg = self._viewer_cfg()
        axis_label = {"TOF": "TOF (ns)", "KE": "KE (eV)", "BE": "BE (eV)"}[self._axis_mode()]

        fig = Figure(figsize=(10, 10))
        gs = GridSpec(2, 2, figure=fig, width_ratios=[8, 2], height_ratios=[2, 8], wspace=0.05, hspace=0.05)
        ax_hprof = fig.add_subplot(gs[0, 0])
        ax_main = fig.add_subplot(gs[1, 0], sharex=ax_hprof)
        ax_vprof = fig.add_subplot(gs[1, 1], sharey=ax_main)
        ax_cbar = fig.add_subplot(gs[0, 1])
        mesh = ax_main.pcolormesh(y_centers, xr, normalise_max_abs(shown).T, cmap=cfg.get("cmap", "viridis"),
                                  vmin=_safe_float(cfg.get("vmin", 0.0)), vmax=_safe_float(cfg.get("vmax", 0.4)),
                                  shading="auto")
        ax_main.set_xlabel("File Index")
        ax_main.set_ylabel(axis_label)
        ax_main.set_xlim(y_centers.min(), y_centers.max())
        # largest TOF/energy at the bottom (as in the earlier exports)
        ax_main.set_ylim(np.nanmax(x), np.nanmin(x))
        ax_hprof.plot(y_centers, view.mean(axis=1), "k-", lw=0.5)
        ax_hprof.tick_params(labelbottom=False)
        ax_vprof.plot(view.mean(axis=0), x, "k-", lw=0.5)
        ax_vprof.tick_params(labelleft=False)
        cb = fig.colorbar(mesh, cax=ax_cbar)
        cb.set_label(("norm. intensity " + self._intensity_unit(g)).strip() + self._sign_note())
        fig.suptitle(f"TOF map, {SET_LABELS[self._set_key()]} (axes swapped) with matching profiles", fontsize=14)
        try:
            fig.savefig(filename, format='pdf', bbox_inches='tight', dpi=300,
                        metadata={'Title': f'TOF Analysis - {os.path.basename(self.folder)}',
                                  'Author': 'TOF Explorer 2026', 'Creator': 'Analysis2026.py'})
            QMessageBox.information(self, "Export Successful", f"Plot saved to:\n{filename}")
            logger.info(f"Exported plot to PDF: {filename}")
        except Exception as e:
            logger.exception("Failed to export plot to PDF")
            QMessageBox.critical(self, "Export Failed", f"Failed to export plot:\n{e}")

    # ------------------------------------------------------------ baseline
    def _preserve_original(self):
        if self._original_data is None:
            self._original_data = {sk: {ch: self.data["sets"][sk][ch].copy() for ch in CHANNELS} for sk in SET_KEYS}

    def _load_baseline(self, folder=None):
        baseline_folder = folder or QFileDialog.getExistingDirectory(self, "Select Baseline Folder")
        if not baseline_folder:
            return
        self.progress_label.setText("Loading baseline...")
        self.pbar.setValue(10)
        self._baseline_loader = FastLoader(baseline_folder)
        self._baseline_loader.finished.connect(lambda d: self._on_baseline_loaded(baseline_folder, d))
        self._baseline_loader.start()

    def _on_baseline_loaded(self, baseline_folder, baseline_data):
        self.pbar.setValue(100)
        self.progress_label.setText("Idle")
        if "error" in baseline_data:
            QMessageBox.critical(self, "Error Loading Baseline", baseline_data["error"])
            return
        tof_d, tof_b = np.asarray(self.data["tof"], float), np.asarray(baseline_data["tof"], float)
        if tof_b.size != tof_d.size:
            QMessageBox.critical(self, "Baseline not usable",
                                 f"The baseline has {tof_b.size} TOF samples per file, the data {tof_d.size}. "
                                 "A baseline must be recorded with the same TOF settings.")
            return
        dev = float(np.nanmax(np.abs(tof_b - tof_d)))
        if dev > 1e-6:
            QMessageBox.warning(self, "Baseline TOF axis differs",
                                f"The TOF axes differ by up to {dev:.3g} ns. The subtraction is done "
                                "sample by sample, so check that this is intended.")
        if self._baseline_params is not None:
            self._reset_baseline()  # one baseline at a time
        self._baseline_data = baseline_data
        try:
            self._baseline_window = BaselineWindow(self, baseline_folder, baseline_data)
            self._baseline_window.show()
        except Exception as e:
            logger.exception("Failed to create baseline window")
            QMessageBox.critical(self, "Error", f"Failed to open baseline window:\n{e}")

    def show_baseline_profiles(self, baseline_data, file_start, file_end):
        """Overlay original (red) and baseline (blue) profiles without changing the data."""
        self._baseline_data = baseline_data
        self._baseline_roi = (int(file_start), int(file_end))
        self._preserve_original()
        self.update_plot()

    def _apply_baseline_subtraction(self, params):
        """Subtract the baseline from the original data. Returns True on success."""
        bd = params["baseline_data"]
        bsets = {sk: {ch: np.asarray(bd["sets"][sk][ch], float) for ch in CHANNELS} for sk in SET_KEYS}
        if bsets["tot"]["analog"].shape[1] != np.asarray(self.data["tof"]).size:
            QMessageBox.critical(self, "Baseline not usable", "The baseline has a different number of TOF samples.")
            return False
        fs, fe = int(params["file_start"]), int(params["file_end"])
        fe = min(fe, bsets["tot"]["analog"].shape[0])
        if fe <= fs:
            QMessageBox.warning(self, "Invalid ROI", "The ROI contains no baseline file.")
            return False
        self._preserve_original()
        bp = {"file_by_file": bool(params["file_by_file"]), "baseline_sets": bsets, "file_start": fs, "file_end": fe}
        if not bp["file_by_file"]:
            bp["avg"] = {sk: {ch: bsets[sk][ch][fs:fe].mean(axis=0) for ch in CHANNELS} for sk in SET_KEYS}
        self._baseline_params = bp
        self._baseline_data = bd
        self._baseline_roi = (fs, fe)
        self.data["sets"] = self._subtract_baseline_rows(self._original_data, 0)
        self.btn_reset_baseline.setEnabled(True)
        how = "file by file" if bp["file_by_file"] else f"mean of baseline files {fs}-{fe - 1}"
        self.progress_label.setText(f"Baseline subtracted ({how}).")
        self._notify_analysis("the baseline subtraction changed in the main window")
        logger.info(f"Baseline subtracted ({how})")
        self.update_plot()
        return True

    def _reset_baseline(self):
        """Back to the raw data; overlays and the baseline window are removed."""
        if self._original_data is not None:
            self.data["sets"] = {sk: {ch: self._original_data[sk][ch].copy() for ch in CHANNELS} for sk in SET_KEYS}
        win = self._baseline_window
        self._baseline_window = None
        self._clear_baseline_state()
        if win is not None:
            win.close()
        if self.data:
            self.update_plot()
        self.progress_label.setText("Baseline removed; showing the original data.")
        self._notify_analysis("the baseline subtraction was removed in the main window")

    def closeEvent(self, event):
        self.watch_timer.stop()
        self._cache_writer.wait()  # let the last cache save finish
        for th in (self._baseline_loader, self.loader):
            if th is not None and th.isRunning():
                th.wait()
        if self._analysis_window is not None:
            self._analysis_window.close()
        reply = QMessageBox.question(
            self, "Delete Configuration and Cache?",
            "Do you want to delete the saved configuration file and cache?\n\n"
            f"Config: {CONFIG_PATH}\nCache: {CACHE_NAME} files in data folders",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.No)
        if reply == QMessageBox.Cancel:
            event.ignore()
            return
        if reply == QMessageBox.Yes:
            try:
                if os.path.exists(CONFIG_PATH):
                    os.remove(CONFIG_PATH)
                for folder in (self.folder, (self._baseline_data or {}).get("folder")):
                    if folder:
                        cache = os.path.join(folder, CACHE_NAME)
                        if os.path.exists(cache):
                            os.remove(cache)
            except Exception as e:
                logger.exception(f"Error during cleanup: {e}")
                QMessageBox.warning(self, "Deletion Failed", str(e))
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = TOFExplorer()
    win.show()
    sys.exit(app.exec_())
