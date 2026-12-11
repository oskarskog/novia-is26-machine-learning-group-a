# Activity recognition

Two notebooks read accelerometer and gyroscope recordings, split them into
overlapping windows and classify the activity:

- `time_domain_analysis.ipynb`: time-domain features per window (mean, standard deviation, skewness, ...),
  PCA and classification.
- `frequency_domain_analysis.ipynb`: features from the frequency spectrum only (dominant frequency,
  spectral centroid, band powers, ...), PCA and classification.

Both notebooks are self-contained and use the same windows and exclusions (`SAMPLE_LENGTH`, `OVERLAP` and
`EXCLUDE_SEGMENTS` are defined in each notebook, so keep them in sync if you change them).

## Running in Google Colab

The notebook reads the recordings using the relative path `Activity recordings/`,
so that folder **must be in the Colab workspace** (the notebook's working
directory, `/content` by default) before running it.

1. Open `time_domain_analysis.ipynb` or `frequency_domain_analysis.ipynb` in Colab.
2. Upload the `Activity recordings` folder to the Colab workspace
   (Files pane → upload, or drag and drop it into `/content`).
   Alternatively, mount Google Drive and `%cd` into the folder that contains it.
3. Run all cells.

Expected layout (the zips are read directly, do not unzip them):

```
/content
├── time_domain_analysis.ipynb
├── frequency_domain_analysis.ipynb
└── Activity recordings
    ├── Walking
    │   └── <person>.zip
    ├── Jogging
    │   └── <person>.zip
    └── ...
```

Each zip must contain `Accelerometer.csv` and `Gyroscope.csv`.

Note that Colab's workspace is temporary: uploaded files are lost when the runtime
is recycled, so they need to be uploaded again in a new session.

## Configuration

Set at the top of each notebook:

- `SAMPLE_LENGTH`: window length in seconds
- `OVERLAP`: overlap between consecutive windows in seconds
- `EXCLUDE_SEGMENTS`: time ranges per `(activity, person)` to discard
  (use `inspect_recording(activity, person)` to find them)

## Live phyphox classifier

`activity-classifier-app/` contains the live web app and API. Run the model-export
cells at the end of both notebooks to refresh the bundled classifiers, then follow
[the app README](activity-classifier-app/README.md) to install and start it. The app
serves a phyphox experiment and QR code that POSTs new accelerometer-with-gravity
and gyroscope samples every two seconds over the local network.
