Secondary eclipse-like signal (report Figure 3)

ztf_r/g/i.csv: hmjd is HJD(UTC)-2400000.5; mag and error are
magnitude and effective fitted uncertainty; secondary_phase is modulo-one
phase; secondary_isolated is mag minus the primary and baseline;
secondary_model is the fitted longer waveform; primary_and_mean is the
subtracted component; residual is the final fit residual.

tess_s14/s40/s74.csv: geocentric_btjd_tdb_approx is the detector-centre
correction removed from the cutout time; hmjd_approx is target heliocentric
UTC MJD using Earth-centred geometry; relative_flux/error and background
describe the extraction; weight is the robust fit weight. phase and
secondary_template describe the fixed ZTF waveform. secondary_model is its
fitted amplitude times the template; primary_and_trend is the subtracted
component; secondary_isolated and residual give the plotted and final
residual flux. Figure flux axes are in parts per thousand.

models.json supplies dense model phase curves; the TESS curves include
exposure integration. export_eclipse_signal.py regenerates these from the analyses.
