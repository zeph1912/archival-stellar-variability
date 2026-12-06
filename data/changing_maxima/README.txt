Changing-maxima measurements (report Figures 6 and 7)

source_summary.csv identifies the twelve reported sources, coordinates,
reference periods, selected chronological ZTF years, and signed g contrast
changes with cluster errors in magnitudes. r_delta_mag uses the original
high-minus-low selection order. To obtain its chronological sign, multiply
it by the sign of g_delta_chronological_mag. The analysis/maxima module
also retains four comparison candidates used to test the selection criteria.

annual_maxima.csv: oid, band and year identify each fit. contrast_mag is the
model magnitude in fixed peak window A minus that in window B; error_mag
is the larger one/seven-day cluster error. Annual bins begin at HMJD 58119
with width 365.25 days.

tess_contrasts.csv: sector, start_utc and end_utc identify the two epochs.
contrast_ratio = (F_B - F_A) / H2, where F_A and F_B are the fitted
fluxes in windows A and B and H2 is the second-harmonic semiamplitude.
Positive means A is fainter, as for the ZTF magnitude contrast m_A - m_B.
error_ratio is its cluster standard error, and second_harmonic_snr is
the signal-to-error ratio for H2. The ratio is dimensionless and is not
numerically comparable to the ZTF change in magnitudes. The TESS epochs
usually differ from the ZTF year pair.
