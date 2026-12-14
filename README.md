# Gaussian Splat Capture Studio

Local-first video-to-3D capture for phone and drone footage.

## Development status

The project is being initialized. The CPU reconstruction prototype uses feature matching, camera pose estimation, stereo geometry, and Gaussian initialization. Photometric Gaussian optimization, metric/geographic alignment, Android-native reconstruction and production quality are not yet validated.

The reconstruction server is required; opening an HTML file directly on Android cannot run the Python engine. Portable outputs are Gaussian PLY, RGB PLY and a scene ZIP with camera poses and manifest.

## Acceptance criteria

- Import original overlapping video, not a screen recording of another reconstruction.
- Recover camera poses and actual three-dimensional geometry.
- Render an interactive scene and download valid portable assets.
- Distinguish synthetic-fixture tests from real phone/drone footage and initialized Gaussians from trained 3DGS.
