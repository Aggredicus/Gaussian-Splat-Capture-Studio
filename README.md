# Gaussian Splat Capture Studio · v0.2

Local-first video-to-3D capture for phone and drone footage. The CPU engine estimates real multiview geometry and initializes Gaussians; it does not optimize their appearance. The optional GPU engine invokes Nerfstudio Splatfacto; real GPU execution is not validated. The bundled offline viewer shows point geometry, not photorealistic anisotropic Gaussian rendering.

## Quick start (Windows / Linux)

Install Python 3.10–3.13 and use a terminal in this folder:

```sh
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8765/ on the computer running the server. Import an original MP4/MOV, select Draft, click **Import to workspace**, then **Build 3D scene**. Download the PLY or ZIP after processing. The `demo.mp4` synthetic clip is included for a smoke test (or generate it with `python make_demo.py demo.mp4`). Use `python3` instead of `python` if required. The server and projects stay on your computer.

## Use your Android phone

On a trusted private Wi-Fi network, find the workstation's private IPv4 address (Windows: `ipconfig`; Linux: `ip addr`). Start the server with:

```sh
python app.py --lan-host 192.168.1.25 --no-browser
```

Replace that example with the workstation's actual address. Open the exact pairing URL printed in the terminal on your phone (same Wi-Fi). The URL contains a random secret; keep it private. The server binds only to the selected address and checks a session cookie and request origin. Allow incoming TCP 8765 on your private firewall if needed. Plain HTTP is unencrypted: do not use on public Wi-Fi or expose to the internet. Stop the server when done. No Android-native reconstruction or physical-device test has been completed. Do not open `static/index.html` in Android's file viewer; it needs the server. `viewer-offline.html` can independently open existing binary PLY files where local HTML scripts/WebGL are supported.

## Optional photorealistic reconstruction (unverified)

Install [Nerfstudio](https://docs.nerf.studio/quickstart/installation.html), CUDA, COLMAP and FFmpeg in a compatible environment. Launch `python app.py --engine gpu`. GPU toolchain is checked before processing. GPU output has a Gaussian PLY and dataset metadata; pose coordinates may differ from the exported splat frame. The current viewport is a point preview even for GPU results. Full GPU training and photorealistic rendering are not yet validated.

## Exports

- `scene.ply`: binary Gaussian-format PLY, initialized isotropic Gaussians on CPU; trained splats if the GPU pipeline succeeds.
- `cloud.ply`: binary RGB point cloud (CPU only).
- `scene.zip`: scene and `manifest.json`, camera metadata, plus cloud on CPU.

All geometry is arbitrary scale, not georeferenced. CPU intrinsics are estimated with a default field of view, and no lens distortion calibration or bundle adjustment is performed. Capture translated, overlapping views of stationary textured subjects. A screen recording of a reconstructed scene is not original camera data. Multiple clips and survey-grade geospatial outputs are not supported yet.

## Tests and known limits

Run `python -m unittest test_app.py` for API / pairing checks and mocked GPU integration. Run `python test_real.py` for actual CPU reconstruction via HTTP from the synthetic fixture. It writes exported artifacts to the test output directory. The browser test in `test_e2e.py` requires Playwright and Chromium; it could not complete in the current environment due to administrator navigation policy. It is not counted as passed. CPU quality on original phone/drone footage, physical Android use, GPU optimization, and viewer interaction are unverified. This is a functional reconstruction prototype, not a production-ready mobile application.
