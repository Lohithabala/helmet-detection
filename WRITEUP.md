# Helmet Detection for Worksite Safety

## Problem
Supervisors cannot watch every worker all the time. This system flags people
without helmets in images and video.

## Data
Kaggle Hard Hat Detection dataset (Pascal VOC labels), converted to YOLO format.
`head` is used as `no-helmet`; the sparse `person` class is dropped.
Split: 80% train, 10% validation, 10% test (seed 42).

## Method
YOLOv8n with pretrained weights, chosen because it is small, fast and practical
to fine-tune. Image size 640, 30 epochs, early stopping (patience 8).

## Results
| Class | Test mAP@0.5 |
|---|---|
| helmet | 0.950 |
| no-helmet | 0.906 |
| overall | 0.928 |

The test set had 500 images. no-helmet scored lower than helmet and had fewer
examples (580 boxes against 1832).

## Limitations
- Small, distant or hidden heads may be missed.
- Detection is per frame, so one person is not tracked over time.

## Future work
More bare-head examples, tracking and alerts.
