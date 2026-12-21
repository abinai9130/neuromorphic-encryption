# Experimental data audit

## Findings

| Evidence | Result | Interpretation |
| --- | --- | --- |
| [15 numerical exports](unlabeled-summary.csv) | Two blocks per file, 8,065 entries per block across files | Target identities and independence of the recordings are unknown. |
| [30 plotted traces](plot-checks.csv) | Each trace had at least 99.98% of pooled trace pixels within two pixels of the redrawn curve | This checks display consistency. It cannot establish the physical meaning of the series. |
| [Initial recordings](recording-checks.csv) and [two additional recordings](recovered-recordings.csv) | 4,432 strictly readable frames from 4,436 video packets | Playback timestamps follow a 30 fps grid. Original event timing is unknown. |
| [Chart stills](still-sources.csv) | In nine available chart and video pairs, each still matched frame zero of its namesake most closely at both comparison sizes | This supports file pairing only. |
| [Additional source checks](figure6-source-check.csv) | The control matched output 29 frame zero. The best frame for each of the two other panels changed with scale. | The sources of panels A and B remain unconfirmed. Source matching cannot quantify the accuracy of panel C. |

The initial [inventory](export-audit.csv) and [file hashes](file-verification.csv)
cover 15 text files, 15 TIFF plots and ten videos. The supplementary batch
adds outputs 22 and 26. The original AVIs for 1, 4 and 6–10 were unavailable
for this audit. Output 1 was checked using the MP4 rendition.

### Decoding failures

Each of these MJPEG packets also failed an isolated decoding check.
The CSV indices start at zero. No missing frame was interpolated.

| Output | Frame index | Playback time in seconds |
| --- | ---: | ---: |
| 2 | 204 | 6.800 |
| 14 | 221 | 7.367 |
| 22 | 38 | 1.267 |
| 26 | 235 | 7.833 |

The [sensitivity analysis](sensitivity.csv) gives each numbered file equal
weight. Excluding outputs 2 and 14 leaves the medians of the file medians
unchanged at 0.021762 and 274.106, rounded. Outputs 22 and 26 have no paired
text files. These descriptive statistics do not measure reconstruction
accuracy. No matched experimental reference and reconstruction arrays
were available for a full-reference comparison.

## Reproducing the checks

Run from the repository root with Python 3.12, the dependencies in
`setup-cloud.sh`, FFmpeg, FFprobe and Poppler's pdfimages. The evidence
files are separate from the public repository. Set EXPORTS to the initial
batch, EXTRA to the directory containing the two additional videos, and
PDF to the full-resolution source document. The chart geometry, PDF
pages and playback grid in these checks are specific to this dataset.

```bash
python audit_exports.py "$EXPORTS" --summarize > /tmp/summary.csv
python check_recordings.py "$EXPORTS" > /tmp/recordings.csv
python check_recordings.py "$EXTRA" > /tmp/additional.csv
python check_export_plots.py "$EXPORTS" > /tmp/plots.csv
python check_sensitivity.py "$EXPORTS" docs/export-audit.csv > /tmp/subsets.csv
python check_still_sources.py "$EXPORTS" docs/file-verification.csv 144 > /tmp/stills144.csv
python check_still_sources.py "$EXPORTS" docs/file-verification.csv 96 > /tmp/stills96.csv
python check_figure6_sources.py "$EXPORTS" "$PDF" "$EXTRA" > /tmp/panels.csv
python verify_pdf_still.py "$PDF" "$(find "$EXPORTS" -name 'output29 (1).avi' -print -quit)"
python verify_exports.py "$EXPORTS" docs/unlabeled-summary.csv > /tmp/checks.csv
```

The last command deliberately exits with status 1 when strict decoding
fails, including for the two known failures in the initial batch. The two
still tables are combined in the published CSV. The control still on page
34 exactly matched all 921,600 decoded RGB channel values in frame zero of
output 29 at native size. This finding applies only to that still.

Run `python -m unittest discover -s tests` for checks that require no
private input files. Passing these tests does not clear video errors.

## Interpretation and sources

[Prophesee's frame generation interface](https://github.com/prophesee-ai/openeb/blob/9003b5416676e78ba994d912087486cfa94fae73/sdk/modules/core/cpp/include/metavision/sdk/core/algorithms/periodic_frame_generation_algorithm.h#L32-L53)
distinguishes accumulation time and frame generation rate. The native
sensor model, laser wavelength, original timing settings and equipment
cost still require independent acquisition records.

[NumPy](https://github.com/numpy/numpy/blob/v2.3.5/numpy/random/mtrand.pyx#L1472-L1500)
defines the Gaussian scale as standard deviation. A rectangle spanning
half the width and half the height masks one quarter of the image.
The demo now reports masked area and noise standard deviation. See
[scikit-image](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/metrics/_structural_similarity.py#L95-L98)
for SSIM configuration differences. Simulation, literature and measured
results must be identified separately.
