# CourtVision Pro v3 · Apex Spatial Edition

**How much can one broadcast camera tell us about an NBA possession?** In this Knicks–Spurs play, the defender cuts the gap from **6.13 m to 3.03 m in 0.80 seconds**. New York still makes the three.

[**Watch or download the full widescreen demo**](https://raw.githubusercontent.com/MikaelArustamov/CourtVision-Pro/main/outputs/demo_widescreen_v3_apex_16x9.mp4) · [MP4 on GitHub](outputs/demo_widescreen_v3_apex_16x9.mp4) · [Inference](apex_perception.py) · [Renderer](apex.py)

[![The shooter and closing defender with pose overlays, floor graphics and a tactical court](apex-preview.jpg)](https://raw.githubusercontent.com/MikaelArustamov/CourtVision-Pro/main/outputs/demo_widescreen_v3_apex_16x9.mp4)

**1920 × 1080 · 59.94 fps · 15.8 seconds · Silent · H.264**

## What to watch

| Time | On screen | How it works |
|---|---|---|
| 0:00 | Court scan passes behind players’ shoes | The inverse homography projects graphics onto the floor. YOLO11l-seg masks restore people and the ball over those graphics. |
| 0:05 | The defense collapses and the pass reaches the wing | The mint line uses observed ball progress along the passer-to-receiver floor segment. The board shows Voronoi cells clipped to the attacking half. |
| 0:08 | The defender races to contest | YOLO11l-pose runs on just two player crops. The gap comes from their tracked court positions. |
| 0:11 | The ball arcs toward the rim | A gravity-constrained trajectory fits the observed ball centres and the calibrated rim. |
| 0:13 | The three goes in | A reviewed net exit confirms the make. The graphic marks the rim contact and replays the movement on the board. |

## What the measurements mean

This is an offline, human-reviewed demonstration using one [NBA Europe broadcast](https://www.youtube.com/watch?v=lKr7_8V75cs). [Court landmarks](assets/calibration_4k.json) anchor the moving camera. [Reviewed positions and action windows](assets/review_4k.json) help preserve ten identities through occlusion. Numbers identify tracks. All timing and distances below use the original footage, before slow motion and analysis holds.

| Measurement | Result for this possession |
|---|---|
| Catch to release | 48 source frames, with 3.10 m less separation between tracks 2 and 10 |
| Right elbow at release | 152.4° in the image plane, estimated from the smoothed shoulder, elbow and wrist |
| Camera alignment | 0.46 px median frame-level reprojection error against optical flow |
| Foreground mask support | 5,193 of 5,370 tracked lower-body regions contained over 150 foreground pixels in a 64 × 72 patch |
| Pose detections | 875/876 shooter and 863/876 defender body joints at confidence ≥0.35 before smoothing |

The mask check measures local foreground coverage. Nearby players can contribute. The camera angle can foreshorten the arm. See [camera geometry](src/homography.py), [track association](src/tracker.py) and [tactical analysis](src/tactics.py) for implementation details.

## Run Apex locally

The public demo above plays independently of the ML setup. Rendering this specific edit requires the matching reviewed source at `assets/sample_nba_4k.mp4` and a trusted local analysis cache at `output/demo_analysis.pkl`. The repository includes the calibration and review files. Raw broadcast footage, model weights and local caches are excluded. A fresh transcode can change the frame alignment and checksum. Apex checks the source against the SHA-256 in the calibration file.

Use Python 3.12, uv, FFmpeg and ffprobe. Run from the project root. With the matching source in place, build the base cache once, then run the three Apex passes.

```bash
uv sync --locked
uv run python main.py --analysis-only --save-analysis output/demo_analysis.pkl
uv run python apex_perception.py flow
uv run python apex_perception.py seg
uv run python apex_perception.py pose
uv run python apex.py --output outputs/local
```

Ultralytics fetches missing model weights on first use. The inference passes select CUDA, Apple Metal or CPU. With valid caches, rerun only the final command. It renders both 4:5 and 16:9 at 2× resolution per axis and downsamples with Lanczos.

## Episode 1 · How the shot opened

[Watch the vertical edit](outputs/demo_linkedin_ep1.mp4) · [Double-team](outputs/ep1_slide_1.png) · [Closeout](outputs/ep1_slide_2.png) · [Make](outputs/ep1_slide_3.png)

With FFmpeg on PATH and the reviewed assets/sample_nba_4k.mp4 and output/demo_analysis.pkl in place, run the following from the project root.

```bash
uv sync --locked
uv run python episode1.py
```

The 420-frame cut uses the same closing defender (track 10) and shooter (track 2). Their estimated floor separation falls from 6.13 m at the catch (frame 923) to 3.03 m at release (971). The mint trace follows cached ball centres in the broadcast. The board diagrams the pass between floor positions with the same timing. Short holds emphasize the opening and catch. The release and shot run at half speed with an original synthesized soundtrack.

## Earlier v2 masters

Run from the project root with FFmpeg and ffprobe on PATH. Use uv with Python 3.12 and the checked-in uv.lock. Source media, weights and pickle caches are local files. Only load trusted local pickle files.

```bash
uv sync --locked
uv run python main.py --reuse-analysis output/demo_analysis.pkl --layout vertical --output output/demo_vertical_4k_master.mp4
uv run python main.py --reuse-analysis output/demo_analysis.pkl --layout horizontal --output output/demo_horizontal_4k_master.mp4
uv run python scripts/validate.py assets/sample_nba_4k.mp4 output/demo_analysis.pkl output/demo_vertical_4k_master.mp4 output/demo_horizontal_4k_master.mp4
uv run python scripts/check_labels.py output/demo_analysis.pkl
```

To verify the existing sample and rebuild perception, run the following commands before rendering. The full analysis uses YOLO11l on each source frame and a second pass on a crop. The cache fingerprint includes the video bytes, calibration, review and analysis settings. Rebuild after changing model weights or perception code.

```bash
uv run python scripts/fetch_sample.py
uv run python main.py --analysis-only --save-analysis output/demo_analysis.pkl
```

The renderer composites on 2160 × 3840 or 3840 × 2160, then downsamples. It uses alternate source frames through the approach and each source frame from frame 930 for a half-speed finish. The HUD clock and event log use source time. The edit retimes audio in sync, then fades it under a 0.35-second video dissolve.

### Reading the v2 overlay

Cyan represents New York and pink represents San Antonio. Map numbers identify tracks. The filled marker follows possession. Voronoi control measures the share of the full court nearest each team. Nodes move slightly apart in crowds for readability. A mint lane represents a suggested pass. The terminal log captures the distance at the time of each event.

The inverse court transform places the scan, defensive convex hull, nearest-opponent links, screen brackets and passing lane on the floor. A red link highlights rapid gap closure. At release the shot quality estimate freezes. The ball trail follows a gravity-constrained 3D fit from a single viewpoint, adjusted for camera motion and residual projection error. Height, speed and separation are estimates. Shot quality uses distance and openness and has no league calibration.

### Review and scope

This possession uses four court landmark sets, optical flow, robust homography fitting and two-way EMA correction. YOLO11l runs at 1280 pixels with person and ball thresholds of 0.35 and 0.15. A radial colour detector supplements the ball proposals. Short ball gaps of up to 28 frames use shape-preserving interpolation. The marker disappears when evidence runs out.

The reviewed roster, feet, possession intervals, ball search areas, exclusions, screen candidates and shot windows live in assets/review_4k.json. Feet are x,y pairs for IDs 1–10 on a 640 × 360 proxy. ByteTrack measurements are assigned one-to-one in court coordinates. Reviewed curves bridge missing measurements. Detection of a rise and descending rim contact gates the manually verified make. The review is specific to this cut. Local QA measurements are in output/QA_v2.md.

## Other footage

The acquisition script prioritizes 2160p, then 1440p and 1080p60, and verifies cuts using PySceneDetect. For an alternative possession, select an 18–22 second window and visually verify the players and outcome.

```bash
uv run python scripts/fetch_sample.py --file /path/to/game.mp4 --start 125 --duration 20 --output assets/other.mp4
uv run python main.py --input assets/other.mp4 --layout vertical --output output/other.mp4
```

A fresh download or transcode can differ in bytes or timing. A checksum mismatch disables this sample's review, camera calibration and team labels. For a new edit, create a separate YAML file, calibrate the camera with calibrate.py, review the roster and action windows and set the corresponding paths and attacking direction. Generic clips use the baseline tracking pipeline. For the original settings, see [v1 documentation](README_v1.md) and use config_v1.yaml with the corresponding local sample and cache.
