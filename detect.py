"""Detect two colors of round sweets. Requires numpy and Pillow."""
import argparse
import json
from collections import Counter
from itertools import groupby

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def components(mask):
    """Join overlapping foreground runs across neighboring rows (8-connected)."""
    parents = []
    spans = []

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    previous = []
    for y, row in enumerate(mask):
        edges = np.flatnonzero(np.diff(row, prepend=False, append=False))
        current = []
        cursor = 0
        for start, stop in edges.reshape(-1, 2):
            x, end = int(start), int(stop)
            i = len(parents)
            parents.append(i)
            while cursor < len(previous) and previous[cursor][1] < x:
                cursor += 1
            j = cursor
            while j < len(previous) and previous[j][0] <= end:
                parents[root(previous[j][2])] = root(i)
                j += 1
            current.append((x, end, i))
            spans.append((x, end, y))
        previous = current
    ordered = sorted(range(len(spans)), key=root)
    for _, members in groupby(ordered, key=root):
        runs = [spans[i] for i in members]
        yield (min(x for x, _, _ in runs), min(y for _, _, y in runs),
               max(end for _, end, _ in runs), max(y for _, _, y in runs) + 1,
               sum(end - x for x, end, _ in runs))


def detect(photo):
    working = photo.copy()
    working.thumbnail((640, 640))
    hsv = np.asarray(working.convert("HSV"))
    # Saturated shells and dark chocolate stand out on the neutral background.
    foreground = (hsv[:, :, 1] > 65) | (hsv[:, :, 2] < 90)
    mask = Image.fromarray(foreground).convert("L").filter(ImageFilter.MedianFilter(3))
    mask = np.asarray(mask) > 0
    detections = []
    for x, y, end, bottom, area in components(mask):
        w, h = end - x, bottom - y
        if (area < max(25, 0.001 * working.width * working.height)
                or not 0.62 <= w / h <= 1.6 or area / (w * h) < 0.56):
            continue

        # Sample the core to reduce the influence of shadows and bright rims.
        core = hsv[y+h//4:bottom-h//4, x+w//4:end-w//4]
        keep = mask[y+h//4:bottom-h//4, x+w//4:end-w//4]
        if not np.any(keep):
            continue
        pixels = core[keep]
        hue = pixels[:, 0].astype(np.float32) * (360 / 255)
        # Unwrap reds across zero before computing the median.
        hue[hue > 320] -= 360
        angle = np.median(hue)
        if np.median(pixels[:, 2]) < 100:
            shade = "brown"
        elif angle < 9:
            shade = "red"
        elif angle < 65:
            shade = "orange"
        elif angle < 180:
            shade = "green"
        else:
            shade = "blue"
        family = "cool" if shade in ("green", "blue") else "warm"
        sx, sy = photo.width / working.width, photo.height / working.height
        box = [round(x*sx), round(y*sy), round(end*sx), round(bottom*sy)]
        detections.append({"class": family, "shade": shade, "box_xyxy": box})
    return sorted(detections, key=lambda d: (d["box_xyxy"][1], d["box_xyxy"][0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo")
    parser.add_argument("--output", default="labeled.png")
    args = parser.parse_args()
    photo = Image.open(args.photo).convert("RGB")
    results = detect(photo)
    draw = ImageDraw.Draw(photo)
    counts = Counter()
    for hit in results:
        color = hit["class"]
        counts[color] += 1
        x, y, end, bottom = hit["box_xyxy"]
        ink = "#005677" if color == "cool" else "#773006"
        draw.rectangle((x, y, end-1, bottom-1), outline=ink, width=2)
        label = f"{color[0].upper()}{counts[color]} {hit['shade']}"
        pos = (min(x, max(0, photo.width - int(draw.textlength(label)) - 2)), y + 2)
        draw.rectangle(draw.textbbox(pos, label), fill=ink)
        draw.text(pos, label, fill="white")
    photo.save(args.output)
    print(json.dumps({"counts": dict(counts), "instances": results}, indent=2))


if __name__ == "__main__":
    main()
