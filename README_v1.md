# CourtVision Pro

The showcase follows one 13.08-second Golden State possession against the Lakers in the fourth quarter. Both layouts share the same court coordinates, possession timeline and tactical events. The source is the [NBA's April 3, 2025 uncut ending](https://www.youtube.com/watch?v=viV__yMK7z4), starting at 39.25 seconds. The source and audio remain the property of their rights holders.

## Reproduce the two exports

Run these commands from the project root with FFmpeg and ffprobe on PATH. The included environment uses Python 3.12. For a new environment, install the packages in requirements.txt.

```bash
source .venv/bin/activate
python main.py --input assets/sample_nba_hq.mp4 --analysis-only --save-analysis output/demo_hq_analysis.pkl
python main.py --reuse-analysis output/demo_hq_analysis.pkl --layout vertical --output output/demo_vertical_hq.mp4
python main.py --reuse-analysis output/demo_hq_analysis.pkl --layout horizontal --output output/demo_horizontal_hq.mp4
python scripts/validate.py assets/sample_nba_hq.mp4 output/demo_hq_analysis.pkl output/demo_vertical_hq.mp4 output/demo_horizontal_hq.mp4
```

The default input is the included HQ clip. The cache fingerprint covers source bytes, analysis options, calibration and review. Recompute the cache after changing analysis code or weights. Only load trusted local pickle files.

## How to interpret the graphics

- Cyan marks Golden State and pink marks Los Angeles. Numbers on the map are track IDs. A filled marker identifies the handler. The green lane and space ring highlight a potential receiver. A gold bracket indicates a detected or interpolated ball.
- Court control uses the Voronoi area of the players currently mapped. Track count changes when the camera cannot see everyone and when a player runs beyond the baseline. Map labels separate slightly in crowds while the underlying geometry remains unchanged.
- Shot quality is a heuristic derived from location and defender distance. It has no league calibration. Open lanes are suggestions. The timestamped playbook records the first observation, so its distances can differ from the live readout.
- Speed uses centered displacement windows on smoothed court positions. Changes of direction are retained by averaging speed magnitudes. Values are capped at 25 km/h. Passes in flight have no assigned speed.

## Review and calibration

This is a human-reviewed edit. YOLO11l runs at 1280 with person confidence 0.35 and sports ball confidence 0.15. A second local YOLO pass and a radial colour filter recover additional ball observations. The review file supplies possession intervals, approximate search regions and exclusions for false positives. Shape-preserving cubic interpolation fills gaps up to 14 frames. Long gaps have no ball marker.

The camera uses court landmarks at frames 0, 150 and 300, optical flow with robust projective fitting, local keyframe rematching and two-way EMA correction with alpha 0.2. The renderer uses the inverse transform for the scan, lane and rings. All reported measurements are estimates from a single broadcast angle.

ByteTrack and jersey clustering feed a reviewed roster. The ten identities and team labels are fixed by assets/review_hq.json. Each row of feet contains ten x,y pairs from a 960 by 540 review image. Zero pairs denote players outside the shot. The tracker interpolates these contacts in metres and matches live observations one-to-one. Unmatched positions use the annotation curve. The tracking and detection rates for this edit do not measure fully automatic performance.

## Other footage

Use a separate output path to preserve the reviewed clip. The acquisition script rejects sources below native 1080p or 29.9 fps and checks the finished cut with PySceneDetect.

```bash
python scripts/fetch_sample.py --file /path/to/game.mp4 --start 39.25 --duration 13.1 --output assets/other.mp4
python main.py --input assets/other.mp4 --layout vertical --output output/other.mp4
```

Different source bytes disable the supplied review and team labels. The pipeline then looks for assets/other.calibration.json before attempting automatic line detection. For accurate results make a separate YAML config, remove tracking.review and analytics.attacks_right, change render.team_names and set court.calibration to a dedicated file. Use calibrate.py with that config and check visible landmarks. The four-corner automatic estimate is approximate for partial courts.
