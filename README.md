# Activity recognition

`analysis.ipynb` reads accelerometer and gyroscope recordings, splits them into
overlapping windows and extracts features per window (with the activity as a feature).

## Running in Google Colab

The notebook reads the recordings using the relative path `Activity recordings/`,
so that folder **must be in the Colab workspace** (the notebook's working
directory, `/content` by default) before running it.

1. Open `analysis.ipynb` in Colab.
2. Upload the `Activity recordings` folder to the Colab workspace
   (Files pane → upload, or drag and drop it into `/content`).
   Alternatively, mount Google Drive and `%cd` into the folder that contains it.
3. Run all cells.

Expected layout (the zips are read directly, do not unzip them):

```
/content
├── analysis.ipynb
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

Set at the top of the notebook:

- `SAMPLE_LENGTH`: window length in seconds
- `OVERLAP`: overlap between consecutive windows in seconds
- `EXCLUDE_SEGMENTS`: time ranges per `(activity, person)` to discard
  (use `inspect_recording(activity, person)` to find them)
