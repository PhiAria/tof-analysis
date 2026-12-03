# tof-analysis

PyQt5 viewer and analysis for time-of-flight photoelectron (TRPES) scans.

- `Analysis2026.py`: one `TOF_n.dat` per delay step (time, AVG, CNT) plus `log.dat`.
- `Analysis2026_chopper.py`: chopper scans, with `TOF_n.dat` (pump on, pump off) and `XUV_n.dat` (on − off) per step, all per shot.
  The viewer switches between pump-probe, baseline and baseline-subtracted maps, and the analysis asks which data set to use.

Both apps share these features:
- Advanced analysis as in the TRPES notebook, set up in a pop-up wizard:
  - each round trip of the stage is folded by measured stage position;
  - space-charge correction;
  - dynamics fit;
  - FFT over lab time.
- Energy calibration (KE/BE) with the Jacobian.
- Subtraction of a baseline recorded in another folder.
- Gaussian fits on the profiles.
- PDF export.
- Auto-watch of a folder while it is being written.

Run with `python Analysis2026.py` or `python Analysis2026_chopper.py`. They need numpy, scipy, pandas, matplotlib and PyQt5.
