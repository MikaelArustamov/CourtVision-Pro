# CourtVision Pro v2 · Action Edition

The Knicks escape pressure and hit a wing three against San Antonio in a continuous [NBA Europe broadcast](https://www.youtube.com/watch?v=lKr7_8V75cs). The reviewed sample contains 1,112 frames at 1920 × 1080 and 59.94 fps. This upload topped out at 1080p60. The 4K designation refers to the graphics canvas. Both final encodes are Full HD.

## Episode 1 · How the shot opened

[Watch the vertical edit](outputs/demo_linkedin_ep1.mp4) · [Double-team](outputs/ep1_slide_1.png) · [Closeout](outputs/ep1_slide_2.png) · [Make](outputs/ep1_slide_3.png)

With FFmpeg on PATH and the reviewed assets/sample_nba_4k.mp4 and output/demo_analysis.pkl in place, run the following from the project root.

```bash
uv sync --locked
uv run python episode1.py
```

The 420-frame cut uses the same closing defender (track 10) and shooter (track 2). Their estimated floor separation falls from 6.13 m at the catch (frame 923) to 3.03 m at release (971). The mint trace follows cached ball centres in the broadcast. The board diagrams the pass between floor positions with the same timing. Short holds emphasize the opening and catch. The release and shot run at half speed with an original synthesized soundtrack.

## Render both layouts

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

## Reading the overlay

Cyan represents New York and pink represents San Antonio. Map numbers identify tracks. The filled marker follows possession. Voronoi control measures the share of the full court nearest each team. Nodes move slightly apart in crowds for readability. A mint lane represents a suggested pass. The terminal log captures the distance at the time of each event.

The inverse court transform places the scan, defensive convex hull, nearest-opponent links, screen brackets and passing lane on the floor. A red link highlights rapid gap closure. At release the shot quality estimate freezes. The ball trail follows a gravity-constrained 3D fit from a single viewpoint, adjusted for camera motion and residual projection error. Height, speed and separation are estimates. Shot quality uses distance and openness and has no league calibration.

## Review and scope

This possession uses four court landmark sets, optical flow, robust homography fitting and two-way EMA correction. YOLO11l runs at 1280 pixels with person and ball thresholds of 0.35 and 0.15. A radial colour detector supplements the ball proposals. Short ball gaps of up to 28 frames use shape-preserving interpolation. The marker disappears when evidence runs out.

The reviewed roster, feet, possession intervals, ball search areas, exclusions, screen candidates and shot windows live in assets/review_4k.json. Feet are x,y pairs for IDs 1–10 on a 640 × 360 proxy. ByteTrack measurements are assigned one-to-one in court coordinates. Reviewed curves bridge missing measurements. Detection of a rise and descending rim contact gates the manually verified make. The review is specific to this cut. Local QA measurements are in output/QA_v2.md.

## Other footage

The acquisition script prioritizes 2160p, then 1440p and 1080p60, and verifies cuts using PySceneDetect. For an alternative possession, select an 18–22 second window and visually verify the players and outcome.

```bash
uv run python scripts/fetch_sample.py --file /path/to/game.mp4 --start 125 --duration 20 --output assets/other.mp4
uv run python main.py --input assets/other.mp4 --layout vertical --output output/other.mp4
```

A fresh download or transcode can differ in bytes or timing. A checksum mismatch disables this sample's review, camera calibration and team labels. For a new edit, create a separate YAML file, calibrate the camera with calibrate.py, review the roster and action windows and set the corresponding paths and attacking direction. Generic clips use the baseline tracking pipeline. The included v1 video, analyses and outputs remain available. Use config_v1.yaml with the original sample and cache for the v1 settings.
