Secondary smooth signals (report Figure 2)

The observational CSVs correspond to the labeled panels: ZTF r, ZTF g and PS1 for 766204400015360; ZTF r, ZTF g and TESS sectors 19 and 43 for 658204100013603. Each companion *_curve.csv gives the plotted fitted line.

ZTF: hmjd is HJD(UTC)-2400000.5; mag and magerr are archive PSF magnitudes and errors. primary_and_mean is the fitted dominant variation plus annual offset. secondary_isolated_mag is mag minus that fit. phase uses HMJD 59580 and the r-band secondary frequency.
PS1: hmjd is the heliocentric UTC time converted from MJD(TAI); mag_ab and magerr are AB magnitudes and propagated errors. filter_id 1-5 denotes g,r,i,z,y. primary_and_mean includes separate filter means and dominant waveforms. secondary_phase uses HMJD 59580. secondary_isolated is mag_ab minus primary_and_mean.
TESS: btjd is BJD(TDB)-2457000. relative_flux is background-subtracted aperture flux divided by its median; relative_error is the propagated aperture error; background is the outer-pixel median in electrons/s/pixel. primary_and_trend is the dominant variation plus spline and background terms. secondary_isolated is relative_flux minus primary_and_trend. secondary_phase uses the r frequency and numerical reference 59580 in BTJD coordinates; aligned_phase shifts each sector so fitted maximum flux is phase zero. This shift is only for display. residual is the observation minus the complete fit.

Magnitudes and residual magnitudes are in mag; times are in days; all phases are dimensionless. Curve columns give phase and model magnitude or relative flux. The analysis applies no flux or magnitude clipping. Larger symbols are bin averages; TESS is displayed as bin averages only. All observations used to construct the bins are supplied.
