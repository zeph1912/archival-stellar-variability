Eclipse timing (report Figure 5)

tess_eclipse_centres.csv contains 46 local eclipse measurements. source/oid
and sector identify the observation; eclipse is primary or secondary.
epoch_bmjd_tdb is approximate target BJD(TDB)-2400000.5. shift_cycles is the
measured arrival-phase shift; phase_error_cycles is the largest tested
cluster error; fref is cycles/day. oc_minutes is shift/fref*1440 after a
separate best weighted linear trend is removed from each eclipse series.
error_minutes is its converted error.

independent_timing_fits.json gives independently computed weighted fits. The
polynomial variable is (BMJD-59580)/1000. Its coefficients are in minutes.
linear_seasonal_timing.csv contains the LINEAR ZTF seasonal fits, including
all/primary/secondary windows. oc_min and oc_error_min are minutes relative
to the reference clock; phase_shift uses the phase-law convention, whose
sign is opposite to an arrival-phase shift. kind=all is plotted.

The v6_gsc_s59_pixels.npz file stores the 11 x 11 calibrated median and fitted
bright-minus-faint TESS sector-59 maps for GSC 02388-00002. The full gsc
analysis writes the matching array under analysis/gsc/results/.
