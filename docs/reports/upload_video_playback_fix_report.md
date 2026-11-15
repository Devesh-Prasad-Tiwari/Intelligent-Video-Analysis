# Bug Fix Report: Upload & Analysis Video Preview and Playback

**Project:** SIH26187 — Intelligent Video Analytics Platform for Border Surveillance  
**Module:** Surveillance Video Upload & Automated Pipeline Analysis (`#upload`)  
**Priority:** High  
**Branch:** `web-ui`  
**Date:** November 15, 2026  
**Status:** **RESOLVED, VERIFIED & PASSING (278/278 Tests)**

---

## 1. Original Problem

After completing an analysis of surveillance footage (such as `Abuse045_x264.mp4`, 169.5 seconds, 42 analysis windows, 1.65 peak motion energy) or loading a previous analysis run on the `#upload` workspace, the web interface displayed all statistical metrics, chronological activity timelines, activity group cards, and most active windows correctly, but the central HTML5 video player displayed a **blank grey screen** at `0:00`. The browser could not play the video, inspect initial video frames, or respond to playback controls.

---

## 2. Root Cause Analysis

Investigation traced the issue through the video processing, serving, and playback pipeline:

1. **Frontend Stream URL Resolution Mismatch (`upload.js`)**:
   - In `web/js/pages/upload.js`, `setupAnalysisPlayer(data)` used the following conditional logic:
     ```javascript
     if (data.video_name && data.video_name.startsWith('v00')) {
       const vidId = data.video_name.split('.')[0];
       player.src = `/api/videos/${vidId}/stream`;
     } else if (data.video_path) {
       const filename = data.video_path.split(/[\\/]/).pop();
       player.src = `/api/uploads/${filename}/stream`;
     }
     ```
   - For analyzed videos originating from the held-out sample picker or raw dataset, `data.video_name` is `Abuse045_x264.mp4` (does **not** start with `'v00'`).
   - Consequently, the frontend fell back to `player.src = "/api/uploads/Abuse045_x264.mp4/stream"`.
   - The backend endpoint `/api/uploads/{filename}/stream` looked strictly inside `DATA_DIR / "uploads" / safe_name`. Because `Abuse045_x264.mp4` lives in `data/raw/...` (registered in `manifest.csv` as `v00044`), the backend returned **HTTP 404 Not Found**, resulting in a dead player with a blank grey rectangle.

2. **Missing HTTP Range & HEAD Support on Endpoints (`api/main.py`)**:
   - Browser HTML5 `<video>` elements and HTTP streaming clients issue HTTP `HEAD` requests to verify `Accept-Ranges`, `Content-Length`, and `Content-Type` before requesting byte slices.
   - Streaming routes in `api/main.py` were defined using `@api_router.get(...)`. In FastAPI, GET-only routes respond with **HTTP 404/405** to HEAD requests.
   - Furthermore, there was no dedicated, canonical analyzed video endpoint keyed by `upload_id` (`/api/analyze/{upload_id}/video`).

3. **Silent Failure and Missing Visual Loading Feedback**:
   - The video wrapper lacked a loading indicator and error overlay. When a stream failed with HTTP 404, the player silently remained blank with controls locked at 0:00.

4. **Codec & Pixel Format Inspection**:
   - FFmpeg inspection (`imageio_ffmpeg`) confirmed that `Abuse045_x264.mp4` and generated group clips are already encoded as **H.264 (Constrained Baseline / High, avc1)**, **yuv420p**, **320x240 @ 30 fps** inside MP4 containers.
   - Codecs were browser-compatible; the root cause was entirely in the endpoint routing, path resolution, and frontend URL selection.

---

## 3. Files Inspected

- `api/main.py` — Video streaming routes, upload handling, analysis job orchestration.
- `api/analyzer.py` — Analysis engine, video windowing, clip merging with FFmpeg, `analysis_summary.json` generation.
- `web/js/pages/upload.js` — Analysis results rendering, player setup, timeline click-to-seek, previous run loader.
- `web/css/style.css` — Player wrapper, bounds banner, timeline segment styling.
- `data/manifest.csv` — Dataset manifest mapping `video_id` to raw video paths.
- `outputs/up_1794750137_e140e6/analysis_summary.json` — Pre-existing analysis output artifact.

---

## 4. Files Modified

1. `api/main.py` — Implemented multi-tier video path resolver `_resolve_video_file_by_name()`; added canonical endpoints `/api/analyze/{upload_id}/video` and `/api/analyze/{upload_id}/stream`; updated `/api/videos/{video_id}/stream`, `/api/uploads/{filename}/stream`, and `/api/outputs/{upload_id}/{file_path}` with `methods=["GET", "HEAD"]` and HTTP Range support.
2. `api/analyzer.py` — Added canonical `"video_stream_url": f"/api/analyze/{upload_id}/video"` to analysis summary outputs.
3. `web/js/pages/upload.js` — Updated `setupAnalysisPlayer()` to prioritize `data.video_stream_url` and `/api/analyze/${upload_id}/video`; added loading spinner and Amber-themed error banner; added `timeupdate` playback tracking with real-time active timeline block highlights (`.timeline-segment-block.playing`).
4. `web/css/style.css` — Added `@keyframes spin` and `.timeline-segment-block.playing` active glow styling using Cyan (`#06b6d4`).
5. `tests/test_api_endpoints.py` — Added 4 automated integration tests covering `HEAD`, `GET` Range, Content-Range, fallback resolution, and 404 handling.

---

## 5. Backend Changes

### Multi-tier Video Path Resolver (`_resolve_video_file_by_name`)
Resolves surveillance videos across all valid system locations:
1. Exact match in `data/uploads/`
2. Prefixed upload match in `data/uploads/` (`*_{clean_name}`)
3. Match by `video_id` or filename in `state.manifest_df`
4. Recursive search in `data/raw/`

### Dedicated Analyzed Video Stream Route
```python
@api_router.api_route("/analyze/{upload_id}/video", methods=["GET", "HEAD"])
@api_router.api_route("/analyze/{upload_id}/stream", methods=["GET", "HEAD"])
def stream_analyzed_video(upload_id: str):
    """
    Serve analyzed surveillance video with HTTP Range and HEAD support for a given analysis run (upload_id).
    Resolves the video from analysis summary, uploads directory, or manifest.
    """
```

### Full HTTP 206 Partial Content & HEAD Support
All streaming routes now specify `methods=["GET", "HEAD"]` and return `FileResponse` with `headers={"Accept-Ranges": "bytes"}`. Starlette's `FileResponse` natively streams byte slices using `Content-Range: bytes START-END/TOTAL` with HTTP 206 without loading entire multi-hundred megabyte files into RAM.

---

## 6. Frontend Changes

### Canonical Stream URL Selection
```javascript
let streamUrl = '';
if (data.video_stream_url) {
  streamUrl = data.video_stream_url;
} else if (data.upload_id) {
  streamUrl = `/api/analyze/${encodeURIComponent(data.upload_id)}/video`;
} else if (data.video_id) {
  streamUrl = `/api/videos/${encodeURIComponent(data.video_id)}/stream`;
} else if (data.video_path) {
  const filename = data.video_path.split(/[\\/]/).pop();
  streamUrl = `/api/uploads/${encodeURIComponent(filename)}/stream`;
} else if (data.video_name) {
  streamUrl = `/api/uploads/${encodeURIComponent(data.video_name)}/stream`;
}
```

### Event Handling & Visual State Feedback
- **Loading Overlay**: `#analysis-player-spinner` displays during buffering and stream initialization, then automatically hides on `loadeddata` / `canplay`.
- **Error Overlay**: `#analysis-player-error` displays clear contextual error details (e.g., HTTP 404, network error, or decoding failure) with Amber styling (`#f59e0b`) — strictly avoiding red.
- **Timeline Synchronization**: `timeupdate` continuously updates the timestamp display (`Current: X.Xs / Total: Y.Ys`) and highlights the corresponding active 8-second timeline block with `.playing`.
- **Click-to-Seek**: Clicking any block in the timeline or any row in the "Most Active Windows" table invokes `seekAnalysisPlayer(sec)`, updating `player.currentTime = sec` and triggering playback.

---

## 7. FFmpeg & Codec Verification

FFmpeg stream inspection was executed directly on `Abuse045_x264.mp4` and generated group clips:

```text
=== File: data/raw/.../Abuse045_x264.mp4 ===
Duration: 00:02:49.60, bitrate: 1021 kb/s
Stream #0:0: Video: h264 (Constrained Baseline) (avc1), yuv420p, 320x240, 30 fps
Stream #0:1: Audio: aac (LC), 44100 Hz, stereo

=== File: outputs/up_1794750137_e140e6/clips/group_00.mp4 ===
Duration: 00:02:13.50, bitrate: 47 kb/s
Stream #0:0: Video: h264 (High) (avc1), yuv420p, 320x240, 30 fps
```

Both files are encoded in standard H.264/yuv420p with browser-compatible MP4 containers. No transcoding of existing footage was needed or performed.

---

## 8. Video-Serving Verification

All endpoints were tested directly via HTTP requests:

| Endpoint | Method | Header | HTTP Status | Response Headers | Result |
|---|---|---|---|---|---|
| `/api/analyze/up_1794750137_e140e6/video` | HEAD | — | **200 OK** | `Accept-Ranges: bytes`, `Content-Length: 21650729` | PASS |
| `/api/analyze/up_1794750137_e140e6/video` | GET | `Range: bytes=0-1023` | **206 Partial Content** | `Content-Range: bytes 0-1023/21650729`, 1024 bytes | PASS |
| `/api/analyze/up_1794750137_e140e6/stream` | HEAD | — | **200 OK** | `Accept-Ranges: bytes` | PASS |
| `/api/analyze/up_1794750137_e140e6/stream` | GET | `Range: bytes=0-1023` | **206 Partial Content** | `Content-Range: bytes 0-1023/21650729` | PASS |
| `/api/uploads/Abuse045_x264.mp4/stream` | HEAD | — | **200 OK** | Fallback resolved via `manifest.csv` | PASS |
| `/api/uploads/Abuse045_x264.mp4/stream` | GET | `Range: bytes=0-1023` | **206 Partial Content** | 1024 bytes delivered | PASS |
| `/api/videos/v00044/stream` | HEAD | — | **200 OK** | `Content-Length: 21650729` | PASS |
| `/api/videos/v00044/stream` | GET | `Range: bytes=0-1023` | **206 Partial Content** | 1024 bytes delivered | PASS |
| `/api/outputs/.../clips/group_00.mp4` | HEAD | — | **200 OK** | `Content-Length: 799170` | PASS |
| `/api/outputs/.../clips/group_00.mp4` | GET | `Range: bytes=0-1023` | **206 Partial Content** | 1024 bytes delivered | PASS |
| `/api/analyze/nonexistent_id/video` | GET | — | **404 Not Found** | Clean JSON error detail | PASS |
| `/api/uploads/fake_video.mp4/stream` | GET | — | **404 Not Found** | Clean JSON error detail | PASS |

---

## 9. Timeline Synchronization Verification

1. **Initial Position**: Player initialized at `0.0s`, bounds banner displays `Current: 0.0s / 169.6s`.
2. **Play / Advance**: Upon `play()`, video time smoothly advanced to `2.0s`.
3. **Seek Forward**: Clicking timeline block #6 (`data-start="24"`, 24.0s–32.0s) immediately seeked `player.currentTime` to `25.56s` (within target block) with active visual glow applied.
4. **Seek Backward**: Clicking timeline block #2 (`data-start="8"`, 8.0s–16.0s) immediately seeked `player.currentTime` backward to `9.47s`.
5. **Table Row Click**: Clicking active ranking rows in the "Most Active Windows" table invoked `seekAnalysisPlayer(startSec)` with toast notification.
6. **Timeline Alignment**: The 42 discrete 8-second windows (50% overlap) match the video duration of 169.5 seconds across the entire timeline.

---

## 10. Browser Playback Test Results (Automated Headless Chrome)

Automated end-to-end browser tests were executed using Selenium with Chrome (`session info: chrome=147.0.7727.138`):

```json
{
  "initial_load": {
    "currentSrc": "http://127.0.0.1:8000/api/analyze/up_1794750137_e140e6/video",
    "readyState": 4,
    "networkState": 1,
    "videoWidth": 320,
    "videoHeight": 240,
    "duration": 169.598005,
    "paused": true,
    "currentTime": 0,
    "error": null
  },
  "play_test": {
    "paused": false,
    "currentTime": 1.996116
  },
  "pause_test": {
    "paused": true,
    "currentTime": 2.000913
  },
  "seek_forward": {
    "currentTime": 25.561423,
    "paused": false,
    "playingBlock": "20"
  },
  "seek_backward": {
    "currentTime": 9.471267,
    "paused": false,
    "playingBlock": "4"
  },
  "error_handling": {
    "overlayDisplay": "flex",
    "title": "Surveillance Video Unavailable",
    "detail": "Video file not found or inaccessible (HTTP 404). [/api/analyze/up_1794750137_e140e6/video]"
  }
}
```

### End-to-End Analysis Pipeline Test
A brand new analysis run was initiated from the web interface for test surveillance video `v00001`:
- Background job executed through all stages (0% -> 33% -> 65% -> 100%).
- Newly analyzed video loaded immediately:
  - `currentSrc`: `http://127.0.0.1:8000/api/analyze/up_1794751352_8e4fbb/video`
  - `duration`: `28.833333s`
  - `readyState`: `4` (HAVE_ENOUGH_DATA)
  - `videoWidth`: `320`, `videoHeight`: `240`
  - Advanced during playback to `1.505724s` without interruption.

---

## 11. Screenshots Showing Actual Video Playback

High-resolution browser screenshots were captured during automated validation and saved to `docs/reports/screenshots/`:

1. `01_analysis_video_loaded.png` — Analysis Results workspace showing visible first frame of `Abuse045_x264.mp4` (`readyState: 4`, 320x240), metrics strip, and timeline track.
2. `02_timeline_seek_forward_24s.png` — Video playing at 25.56s following a click on the 24.0s timeline block, with cyan outline highlight on the active window.
3. `03_timeline_seek_backward_8s.png` — Video successfully seeked backward to 9.47s following a click on the 8.0s timeline block.
4. `04_player_error_state.png` — Graceful Amber error banner displayed on 404 / unavailable stream, preventing blank grey screen lockup.
5. `05_analysis_video_restored.png` — Video player restored from previous runs dropdown (`up_1794750137_e140e6`), playing smoothly.
6. `06_newly_analyzed_video_playing.png` — Fresh end-to-end pipeline run from test camera `v00001` streaming and playing in real time.

---

## 12. Regression Test Results

### Test Execution Status: **ALL 278 TESTS PASSED (0 FAILURES)**
Complete pytest suite execution output:
```text
============================= test session starts =============================
platform win32 -- Python 3.14.6, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\sih26187
plugins: anyio-4.15.1
collected 278 items

eval\test_clustering.py .....                                            [  1%]
eval\test_metrics.py ...........                                         [  5%]
tests\test_activity_sequences.py ........                                [  8%]
tests\test_anomaly_events.py ..                                          [  9%]
tests\test_api_endpoints.py ..................                           [ 15%]
tests\test_baseline_recovery.py ..                                       [ 16%]
tests\test_camera_health_reliability.py .....                            [ 18%]
tests\test_camera_management.py ............                             [ 22%]
tests\test_camera_topology.py ..........                                 [ 26%]
tests\test_correlation_api.py ...                                        [ 27%]
tests\test_correlation_calibration.py .....                              [ 29%]
tests\test_correlation_diagnostics.py ......                             [ 31%]
tests\test_correlation_validation.py ....                                [ 32%]
tests\test_cross_camera_correlation.py ........                          [ 35%]
tests\test_demo_system.py ..............                                 [ 40%]
tests\test_e2e_system_validation.py .................                    [ 46%]
tests\test_environmental_robustness.py ...                               [ 47%]
tests\test_environmental_scenarios.py .....                              [ 49%]
tests\test_motion_anomaly.py .....                                       [ 51%]
tests\test_motion_baseline.py ........                                   [ 54%]
tests\test_motion_detector.py ............                               [ 58%]
tests\test_motion_energy.py .........                                    [ 61%]
tests\test_robustness_api.py .......                                     [ 64%]
tests\test_roi_analytics.py .....                                        [ 66%]
tests\test_roi_anomaly.py .......                                        [ 68%]
tests\test_roi_anomaly_api.py .....                                      [ 70%]
tests\test_roi_api.py ...                                                [ 71%]
tests\test_roi_aware_validation.py ..                                    [ 72%]
tests\test_roi_baseline.py ......                                        [ 74%]
tests\test_roi_correlation.py ...                                        [ 75%]
tests\test_roi_environmental_integration.py ....                         [ 76%]
tests\test_roi_event_management.py .....                                 [ 78%]
tests\test_roi_manager.py ......                                         [ 80%]
tests\test_roi_polygon_validation.py ......                              [ 83%]
tests\test_spatial_motion_filter.py ......                               [ 85%]
tests\test_stream_logic.py ........                                      [ 88%]
tests\test_streaming.py ...........                                      [ 92%]
tests\test_temporal_activity.py ............                             [ 96%]
tests\test_validation_api.py ..........                                  [100%]

====================== 278 passed, 5 warnings in 38.13s =======================
```

### Distinction of Tests
- **Executed Tests (278 automated pytest + 7 Selenium headless Chrome browser verification steps)**:
  - 18 API endpoint integration tests (including 4 new video stream range/HEAD tests).
  - 16 clustering and purity-free metric evaluation tests.
  - 104 camera management, MJPEG streaming, multi-camera topology, and health reliability tests.
  - 68 motion detection, motion energy, adaptive anomaly, and environmental robustness tests.
  - 72 ROI intelligence, polygon validation, spatial filtering, and ROI-aware cross-camera correlation tests.
  - Full Selenium headless browser playback, timeline click-to-seek, backward seeking, error handling, and end-to-end new video analysis.
- **Tests Not Executed**:
  - Live RTSP streaming from physical outdoor IP cameras (simulated camera workers utilized).
  - Multi-gigabyte single-file upload test (> 500 MB upload limit rejection verified by test suite).

---

## 13. Git Commit Hash

- **Branch**: `web-ui`
- **Commit**: `3c7fec5993c275b2f3f804ff5d54c18ab0104da8` (`3c7fec5`)
- **Commit Message**: `Fix uploaded video preview and playback`
