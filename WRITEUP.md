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
to fine-tune. Image size 640, up to 30 epochs, early stopping (patience 8).

## Results (fill in after training)
| Class | Test mAP@0.5 |
|---|---|
| helmet | ___ |
| no-helmet | ___ |
| overall | ___ |

Add two correct detections and two failures with screenshots.

## Limitations
- Bare heads are likely rarer than helmets, so check that class separately.
- Small, distant or hidden heads may be missed.
- Detection is per frame, so one person is not tracked over time.

## Future work
More bare-head examples, tracking and alerts.
