# Classical candy detector

Detect and label individual coated sweets on a pale background using NumPy and Pillow. The sample contains five warm-colored and five cool-colored sweets.

![Labeled sweets](labeled.png)

## Run

```sh
python -m pip install -r requirements.txt
python detect.py sweets.png --output labeled.png
```

The command prints JSON with a color group, shade and bounding box for each instance. Coordinates are measured from the upper left in pixels. The right and bottom edges are exclusive. See [the sample output](detections.json).

The detector thresholds saturation and brightness, finds connected foreground regions, filters by size and shape, and classifies the median color near each center. It assumes separated objects on a neutral background. Touching objects may merge.

The [sample photo](sweets.png) is a rotated crop of [smarties.png from OpenCV](https://github.com/opencv/opencv/blob/4.x/samples/data/smarties.png).
