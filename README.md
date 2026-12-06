# Secondary periods, eclipse timing, and changing maxima in archival stellar light curves

**Zhihao Yao · New Jersey Institute of Technology**

A light curve averaged over many cycles shows how a star usually varies, but it can conceal changes between observing seasons. We reanalysed archival light curves of 18 known variables, using ZTF as the main time series and checking individual signals against TESS or Pan-STARRS1 observations. We looked for signals left after accounting for the dominant variation, shifts in eclipse timing, and changes in the relative brightness of the two orbital maxima.

![Three observed effects: phase-folded secondary variability, eclipse timing residuals, and changing maxima.](figures/variability_overview.png)

## Secondary signals

| ZTF source | Repetition period | Observational evidence |
|---|---:|---|
| 766204400015360 | 1.395129 h | Recovered in ZTF `g` and `r` and in Pan-STARRS1. Already [catalogued as a δ Scuti star](https://doi.org/10.5281/zenodo.23609657) (TIC 159098398). |
| 658204100013603 | 13.01544 h | Recovered in ZTF and TESS alongside a 13.47560 h component. |
| 766204400044402 | 14.70755 h | Eclipse-like recurrence in ZTF and TESS at the predicted phase. The photometry does not resolve which star produces it. |

The two smooth signals were fitted jointly with the principal variation. For the 14.70755 h recurrence, the ZTF template was transferred to TESS with the phase and frequency fixed. Neither this check nor the nearby-source checks can assign the longer recurrence to an individual star in the unresolved pair.

![Calibrated TESS cutout with extraction apertures marked.](figures/tess_field.png)

## Eclipse timing

Timing residuals compare measured eclipse centres with a constant-period ephemeris. A quadratic can summarize curvature over the data span; it need not describe future eclipses.

| System | Measured departure | Main limitation |
|---|---|---|
| LINEAR 2542844 | ZTF curvature equivalent to −0.1614 s yr⁻¹; TESS shift agrees | The latest ZTF season departs from the quadratic. |
| WISE J045717.8+285045 | Both minima show about 1.8 min of timing variation | Three TESS epochs alone cannot test a quadratic. |
| GSC 02388-00002 | About 20 min, with a nonquadratic timing curve | A close neighbour complicates attribution. |

![GSC 02388-00002: calibrated TESS image and fitted bright-minus-faint pixel flux.](figures/gsc_field.png)

The sector-59 image places the variable light near the GSC catalogue position; the 2.5-arcsec neighbour is unresolved. See the [timing figure](figures/eclipse_timing.png) and [individual measurements](data/eclipse_timing/).

## Changing maxima

The contrast is the difference between the magnitudes in two fixed phase windows. The ZTF years and windows were chosen in `r` and then evaluated in `g`. The absolute changes below span 0.0246–0.1457 mag. Separate TESS epochs show changes in the normalized contrast (flux in B minus flux in A, divided by the second-harmonic semiamplitude; positive when A is fainter), usually over different intervals, so they are not direct measurements of the same inter-year change or of its amplitude in magnitudes.

| ZTF source | ZTF year bins | Change in `g` (mag) |
|---|---:|---:|
| 746213300004382 | 2018–2019 | -0.0745 |
| 760204100000371 | 2022–2023 | -0.0697 |
| 796213400006862 | 2021–2024 | +0.1162 |
| 648216300005098 | 2020–2023 | -0.1457 |
| 823214400001602 | 2020–2024 | +0.1155 |
| 634214200004512 | 2022–2025 | -0.1051 |
| 724208200007104 | 2021–2023 | -0.0629 |
| 796208400001973 | 2018–2023 | -0.0246 |
| 635206100011348 | 2023–2024 | -0.1224 |
| 798216300005133 | 2019–2023 | -0.0551 |
| 764216200014561 | 2022–2023 | +0.1171 |
| 683201300021472 | 2019–2022 | +0.0645 |

See the [annual ZTF contrasts](figures/maxima_evolution.png) and [TESS sector comparisons](figures/maxima_tess.png). Earlier reports of a system's period, mean brightness trend, or static asymmetry are distinct from measuring how its maxima contrast changes with time.

## Data and analysis

The [full report](stellar_variability_report.pdf) describes the fits, identifies the observing epochs, and compares the measurements with earlier work. [findings.csv](findings.csv) lists identifiers, coordinates, and the measured or reference periods. [data/](data/) contains the numerical figure inputs, and [DATA_CREDITS.txt](DATA_CREDITS.txt) identifies the surveys and their terms.

The full archive contains the raw photometry and extraction inputs. Timing work products also preserve exploratory fits; the reported sample is indexed in `findings.csv`. In that archive, install the pinned [requirements](requirements.txt) in a fresh Python 3.12 environment, then run:

```sh
python reproduce.py --jobs 3
```

Use `python reproduce.py --figures-only` to build the figures from the released measurements and bundled cutouts. No model access is needed.

We used Fourier models, weighted regression, and local fits to eclipse profiles. OpenAI GPT-6 Astra assisted with analysis planning, coding, and examining diagnostics. This work was supported in part by a grant of access to OpenAI models through the ChatGPT for Academic Researchers program.

Original analysis code uses the MIT License; original derived measurements and documentation use CC BY 4.0. Third-party survey and catalogue data retain their own terms. See [LICENSE.txt](LICENSE.txt) and [DATA_CREDITS.txt](DATA_CREDITS.txt).
