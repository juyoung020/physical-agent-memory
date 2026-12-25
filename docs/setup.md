# Setup

From a fresh clone to (1) the simulated desk demo and (2) the live desk map from the real SO-101 arm with its wrist RealSense D435, on one Windows or Linux PC with an NVIDIA GPU. The pipeline is the default one: C-RADIOv4 → SAM 3 masks, object identity from RADIO's DINOv3 head, object names from RADIO's SigLIP2-giant head, AdaPoinTr shape completion, Depth Anything 3 depth in the simulation and the D435 depth on the real arm.

Commands below are for a Windows command prompt (`cmd.exe`) and work the same in PowerShell; on Linux write the paths with `/` (`target/release/pam-arm`). No environment variables are needed: the build and the programs find CUDA, the GPU generation, MuJoCo, ONNX Runtime and librealsense themselves, and each variable named below only overrides what they find.

## 1. What the PC needs

| | Version | Notes |
|---|---|---|
| Windows or Linux | Windows 10 or 11, x64; or Linux x64 (tested Ubuntu 22.04) | Linux packages: `sudo apt install build-essential pkg-config libssl-dev curl git`. |
| NVIDIA GPU | RTX 30 series or newer | Tested on an RTX 5070 Ti 16 GB (`sm_120`) and an RTX 3060 (`sm_86`). The build asks `nvidia-smi` for the GPUs of the PC and builds the kernels for them; `PAM_CUDA_ARCH` (e.g. `86`, or `86,120`) picks other generations. The sim demo uses about 6.5 GB of GPU memory, the live map about 5 GB. |
| NVIDIA driver | one that supports your CUDA Toolkit | Tested with 621.47. |
| Visual Studio 2022 Build Tools (Windows) | MSVC v143 (tested 14.44) + Windows SDK | Install the "Desktop development with C++" workload. |
| CUDA Toolkit | 12.8 or newer (tested 13.4) | The build finds it in `PAM_CUDA`, `CUDA_PATH`, `CUDA_HOME`, the folder of `nvcc` on `PATH`, then the default install folder (the newest `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*`; on Linux `/usr/local/cuda`, `/usr/local/cuda-*`, `/opt/cuda`). |
| Rust | stable 1.92 or newer (tested 1.99; the `ort` crate needs 1.92), from [rustup.rs](https://rustup.rs) | Default toolchain (`x86_64-pc-windows-msvc` on Windows). |
| MuJoCo | 4.0.1 | The build looks in `PAM_MUJOCO`, the repository's `models\mujoco-4.0.1`, `%USERPROFILE%\mujoco-4.0.1` (Linux: `~/mujoco-4.0.1`, `~/skillarm/third_party/mujoco`, `~/.mujoco/mujoco-4.0.1`, `/opt/mujoco-4.0.1`, `/usr/local`) and otherwise downloads [the 4.0.1 release](https://github.com/google-deepmind/mujoco/releases/tag/4.0.1) into `models\mujoco-4.0.1` with `curl` and `tar`. On Windows the build copies `mujoco.dll` next to the programs; on Linux the programs find `libmujoco.so` in that folder. |
| Git | any | |
| Disk | about 10 GB | 7.3 GB of model files and sim objects, about 2 GB for the build. |
| Internet | for the build and the first `pam-arm models fetch` | On Windows the `ort` crate downloads ONNX Runtime while building; the build downloads MuJoCo when it finds none. |

For the real arm, also: librealsense v2.59.2 (Windows: the RealSense SDK 2.0; Linux: a source build, section 5).

## 2. Clone and build

```
git clone https://github.com/juyoung020/physical-agent-memory
cd physical-agent-memory
cargo build --release -p pam-arm -p ondevice
```

The first build takes 5–15 minutes (CUDA kernels). It makes `target\release\pam-arm.exe` and `target\release\ondevice.exe` (on Linux `target/release/pam-arm` and `target/release/ondevice`). Each program also builds on its own (`-p ondevice`, `-p pam-arm`); `pam-arm live` and `pam-arm view` start `ondevice`, so build both for them. A missing MuJoCo or CUDA Toolkit stops the build with a one-line message naming the folder it looked in. `target\release\ondevice --help` lists every option of the map program.

### Fast edit loop

The release profile links with full LTO into one code unit: a one-line change in `pipeline/src/maps.rs` rebuilds in about 2 minutes, and `cargo test --release` compiles again with unwinding panics (another 45 s). While changing code, build, test and run with the `dev-fast` profile (same `opt-level 3`, no LTO, 16 code units, incremental, unwinding panics so tests reuse the build):

```
cargo build --profile dev-fast -p pam-arm -p ondevice
cargo test --profile dev-fast -p ondevice -p pam-arm
target\dev-fast\pam-arm view arm\scenes\desk.txt
```

The programs are in `target\dev-fast\`. The first `dev-fast` build compiles everything once (about 3 minutes, CUDA kernels included). On the RTX 5070 Ti PC (32 threads, 2026-12-21), after changing one constant in `pipeline/src/maps.rs`:

| | `--release` | `--profile dev-fast` |
|---|---|---|
| build `-p pam-arm -p ondevice` | 124 s | 10.0 s |
| then `cargo test -p ondevice --no-run` | 43 s | 5.4 s |
| `ondevice` replay of `gate_desk/gt.mmf` (`--seg none`) | 2.8–3.0 s | 2.8–3.0 s |
| `pam-arm plan pick arm/scenes/pick.txt 0` | 1.42–1.49 s | 1.46–1.51 s |

Ship and measure with `--release`.

## 3. Model files, arm meshes and sim objects

None of these are in git. One command lists what the default pipeline, the arm and the simulation need, and where each file was found:

```
target\release\pam-arm models
```

### Hugging Face access for SAM 3

`facebook/sam3` is gated. Once per account:

1. Sign in at [huggingface.co](https://huggingface.co), open [facebook/sam3](https://huggingface.co/facebook/sam3) and accept its license (access is granted after Meta's review).
2. Make a read token under Settings → Access Tokens.
3. Give it to `pam-arm` in the same window: `set HF_TOKEN=hf_...` (PowerShell: `$env:HF_TOKEN="hf_..."`). A token saved by `hf auth login` works too.

The token is sent only to `huggingface.co`. When Hugging Face refuses the token (expired or revoked), `pam-arm` downloads the public files without it and says so once; `facebook/sam3` then needs a new token. `pam-arm models check --remote` asks every source for its size without downloading and shows a gated file without access as `HTTP 401` or `403`.

### Fetch

```
target\release\pam-arm models fetch
```

Model files go to `%ONDEVICE_MODELS%` if set, otherwise to the repository's `models\` (`--to <folder>` picks another folder; then set `ONDEVICE_MODELS` to it). Each file is downloaded to `<file>.part` and checked against its size and SHA-256; an interrupted download resumes when the command runs again. Files already present anywhere in the model folders are skipped. The programs look for model files in `%ONDEVICE_MODELS%`, the working folder's `models\`, the `models\` of the repository holding the executable and, when that repository is a git worktree, of its main checkout, and last in `C:\ondevice\models` (WSL: `/mnt/c/ondevice/models`). The arm meshes (`kin\so101\assets`) and sim objects (`data\sim\gso`) are looked up in the repository holding the executable, the working folder's repository, and the main checkout of a git worktree, first hit wins; a miss names every path tried.

Files already downloaded elsewhere are used as they are:

- A file in the Hugging Face cache (`$HF_HUB_CACHE`, `$HF_HOME/hub` or `~/.cache/huggingface/hub`, e.g. from `hf download facebook/sam3`) of the pinned revision's size is linked (or copied) into the model folder and checked against its SHA-256.
- A file copied from another PC: `pam-arm models fetch --only sam3/model.safetensors --src <file>` (one file per command, checked the same way). A whole model folder of another PC works as it is with `ONDEVICE_MODELS=<folder>`.

| File | Size | Source | Made how |
|---|---|---|---|
| `models/sam3/model.safetensors`, `vocab.json`, `merges.txt`, `LICENSE` | 3.44 GB | [facebook/sam3](https://huggingface.co/facebook/sam3) (gated) | downloaded |
| `models/radio/C-RADIOv4-SO400M/model.safetensors` | 1.72 GB | [nvidia/C-RADIOv4-SO400M](https://huggingface.co/nvidia/C-RADIOv4-SO400M) | downloaded |
| `models/radio/C-RADIOv4-SO400M/adaptors.safetensors` | 172 MB | `c-radio_v4-so400m_half.pth.tar` in the same repository | the `sam3`, `dino_v3_7b` and `siglip2-g` adaptor heads read out of the PyTorch checkpoint by byte ranges (343 MB of its 1.2 GB), F32 → F16 ([identity.md](identity.md#backbone)) |
| `models/siglip2-g/vision_head.safetensors` | 113 MB | [google/siglip2-giant-opt-patch16-384](https://huggingface.co/google/siglip2-giant-opt-patch16-384) | `vision_model.head.*`, `logit_scale`, `logit_bias` read out of its two safetensors files by byte ranges |
| `models/depth/da3_large.safetensors` | 1.64 GB | [depth-anything/DA3-LARGE-1.1](https://huggingface.co/depth-anything/DA3-LARGE-1.1) | downloaded (the simulation's depth; the real arm uses the D435 depth) |
| `models/complete/adapointr_pcn.safetensors` | 130 MB | `AdaPoinTr_PCN.pth` from the [PoinTr](https://github.com/yuxumin/PoinTr) model zoo (Google Drive) | `base_model.*` read out of the training checkpoint by byte ranges, F32 |
| `kin/so101/assets/*.stl` (13 files) | 16 MB | [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) `Simulation/SO101/assets` | downloaded; the arm's MJCF is `kin/so101/so101_task_robot.xml` |
| `data/sim/gso/<object>/` (17 objects) | 185 MB | [Google Scanned Objects](https://app.gazebosim.org/GoogleResearch/fuel/collections/Scanned%20Objects%20by%20Google%20Research) on Gazebo Fuel | every object named in `arm/scenes/*.txt`, unzipped |

The SigLIP2-giant name vectors (`vocab/siglip2-g/indoor.voc`, `structural.voc`) are in the repository.

Each converted file is checked against the SHA-256 of the file the pipeline was validated with, so a conversion gives the same bytes on every PC. `pam-arm models ls <file or URL>` lists the tensors of a PyTorch checkpoint or a safetensors file.

Google Drive sometimes answers with a "quota exceeded" page instead of `AdaPoinTr_PCN.pth`. `pam-arm` then names the Drive page; download the file there in a browser and convert it from disk:

```
target\release\pam-arm models fetch --only adapointr --src %USERPROFILE%\Downloads\AdaPoinTr_PCN.pth
```

`pam-arm models fetch --optional` also fetches the SigLIP2-base text tower, with which the viewer searches memories whose object vectors are SigLIP2-base (768 wide): files from [onnx-community/siglip2-base-patch32-256-ONNX](https://huggingface.co/onnx-community/siglip2-base-patch32-256-ONNX). `--only <text,...>` fetches only the files whose path contains one of the texts.

On Linux the optional files include ONNX Runtime 1.31.0 (`onnxruntime/libonnxruntime.so.1.31.0`, from the [official release](https://github.com/microsoft/onnxruntime/releases/tag/v1.31.0); `pam-arm models fetch --only onnxruntime` fetches just that). The programs load the newest ONNX Runtime of 1.31 or newer from `ORT_DYLIB_PATH`, the program's folder, the model folders' `onnxruntime/`, `~/opt/onnxruntime*` and `/opt/onnxruntime*`, `/usr/local/lib`, `/usr/lib` and ROS's `/opt/ros/*/lib`. The default pipeline runs without it; the viewer's text search then uses its built-in text encoder. On Windows ONNX Runtime is part of the programs.

Run `target\release\pam-arm models` again: it ends with `all default files present`.

## 4. Simulation demo

```
target\release\pam-arm view arm\scenes\desk.txt
```

Open http://127.0.0.1:8092/ in a browser. The wrist camera of the simulated SO-101 sweeps a desk with ten scanned objects; the map, the objects with their names and completed shapes, and the arm at each frame's joint angles appear as the sweep goes. The memory is saved to `data\memory\view_desk\` and the log to `data\memory\view_desk.log`. The command ends when the sweep ends; the viewer stays up until Ctrl-C.

```
target\release\pam-arm view arm\scenes\pick.txt --pick 0
```

maps a smaller desk and then picks object 0 in the physics. More: [sim.md](sim.md), agent commands: [agent-cli.md](agent-cli.md).

## 5. Real arm and wrist D435

### Hardware

- An SO-101 follower arm ([LeRobot SO-101](https://huggingface.co/docs/lerobot/so101)) with six Feetech STS3215 servos, IDs 1–6 (shoulder pan, shoulder lift, elbow, wrist flex, wrist roll, gripper) on one bus at 1 Mbps, through the bus servo adapter's USB serial port. IDs and baud rate are set once per servo as in the LeRobot assembly guide.
- Joint zeros: PAM reads raw servo ticks. Ticks 2047 on joints 1–5 are the MJCF's zero pose, so the horns go on at the servo's middle position as in the LeRobot assembly guide; the remaining few degrees per joint are solved by `pam-arm calib` (step 4 below). The gripper's closed jaws are tick 1333 on the arm the defaults were measured on (`GRIP_TICK0` in `kin/src/lib.rs`).
- A RealSense D435 upright on the printed wrist mount, tilted 36° down, as in `kin/so101/so101_task_robot.xml`. `arm/calib/so101.json` holds the camera pose and lens for that mount; another mount needs its own `cam_pos` / `cam_xyaxes` ([calibration.md](calibration.md#the-file)).
- The D435 on USB 2 at 640 × 480, 15 fps colour and depth is the supported setup (USB 3 runs the same settings).

### Software

Windows: install the RealSense SDK 2.0 v2.59.2: `RealSense.SDK-WIN10-2.59.2.11152.exe` from [the librealsense v2.59.2 release](https://github.com/realsenseai/librealsense/releases/tag/v2.59.2).

Linux: build librealsense v2.59.2 from source with the V4L2 backend (the RSUSB backend needs raw USB access, which fails without extra permissions). ROS 2 humble ships librealsense 2.58, which `pam-arm camera` passes over.

```
sudo apt install git cmake build-essential pkg-config libssl-dev libusb-1.0-0-dev libudev-dev libgtk-3-dev libglfw3-dev libgl1-mesa-dev libglu1-mesa-dev
git clone --depth 1 --branch v2.59.2 https://github.com/realsenseai/librealsense ~/opt/librealsense-2.59.2
cd ~/opt/librealsense-2.59.2
sudo ./scripts/setup_udev_rules.sh
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DFORCE_RSUSB_BACKEND=OFF -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF
make -j$(nproc)
```

The udev rules give your user access to the camera; unplug and replug the D435 after `setup_udev_rules.sh`.

`pam-arm camera` loads the first librealsense of version 2.59 or newer (it asks each library its version) from: `--lib <library>`, `PAM_REALSENSE`, then on Windows `C:\Program Files (x86)\Intel RealSense SDK 2.0\bin\x64\`, `C:\Program Files (x86)\RealSense SDK 2.0\bin\x64\`, `C:\Program Files\RealSense SDK 2.0\bin\x64\`, a source build in `C:\tools\librealsense\build\Release\` ([real-arm.md](real-arm.md#camera-server)); on Linux a source build in `~/opt/*realsense*/` (`build*/`, `lib/`, `install/lib/`), `/usr/local/lib`, `/usr/lib`, `/usr/lib/x86_64-linux-gnu` and `/opt/ros/*/lib`; then the system library path. With only an older one it names it and stops.

### Steps

Each server runs in its own window; stop them with Ctrl-C.

1. **Serial port.** Plug in the servo adapter and find its port in Device Manager → Ports (COM & LPT), e.g. `COM12`.
2. **Servo server** (window 1): `target\release\pam-arm servo COM12`. It reads all six servos once (it stops with a message if one does not answer) and serves joint states on 127.0.0.1:7755 ([real-arm.md](real-arm.md#servo-server)). It moves nothing by itself.
3. **Camera check, then camera server** (window 2):
   ```
   target\release\pam-arm camera --check
   target\release\pam-arm camera
   ```
   `--check` prints the camera's name, serial number, firmware and USB type and the size of one colour and depth frame (640 × 480), then exits. The server serves colour + aligned depth on 127.0.0.1:7756.
4. **Calibrate the joint zeros** once per arm (window 3): with the servo torque off so the joints turn by hand, move the arm to 20 or more still poses over the desk, 1–2 s each, for about three minutes:
   ```
   target\release\pam-arm calib --live
   ```
   It solves the joint zeros from the D435 depth starting from `arm\calib\so101.json`, and writes that file, keeping the one before as `so101.json.bak_<time>` ([calibration.md](calibration.md#depth-camera-d435)).
5. **Live map** (window 3):
   ```
   target\release\pam-arm live
   ```
   Open http://127.0.0.1:8092/ in a browser (when another program holds 8092 the line `8092 in use by …, using 8093` names the port it took; `--port <n>` asks for one port and stops if it is taken) and move the arm over the desk. The map, objects, names and shapes build up as in the demo; the memory is saved to `data\memory\desk\`. This path reads the servos and the camera only. The map changes only while the camera sees the desk: at the rest pose the D435 is nearer to the mat than its minimum range (about 17 cm) and gives no depth, so the log prints `desk not in view` and the viewer shows a grey banner until the arm looks over the desk again. `pam-arm live` runs `pam-arm --live --arm 127.0.0.1:7755 --depth cam` and feeds its stream to `ondevice --stream - --scene-vox 0.001 --floor-z -0.015 --min-depth 0.1 --max-depth 1.2 --out data\memory\desk --serve 8092` (plus `--arm-z <base_z_m>` when the calibration has a base height), and prints the `ondevice` options. Everything `ondevice` prints also goes to `data\logs\live_ondevice_<unix ms>.log`, a new file each start (the newest 20 are kept), so a run started from any shell or script leaves its log. Options: `--arm <host:port>` (another servo server; the camera server is the next port), `--port <n>`, `--bind <address>` (serve the viewer on another address), `--out <folder>`, `--calib <json>`; anything after `--` goes to `ondevice` as it is (`ondevice --help` lists it). Ctrl-C (or SIGTERM / SIGINT, also for a run started in the background) saves the memory folder and stops both programs; a second Ctrl-C stops at once. With `--port`, and in `ondevice --serve`, a port that another program holds on the viewer's address (the bind address, default `127.0.0.1`, or all addresses) stops the start before anything is loaded and names it (`127.0.0.1:8092 is already in use by PID … (ondevice) on 0.0.0.0`); a program on another address of the PC, such as `tailscale serve` on the tailnet address, leaves the viewer running.

Moving the arm from PAM (`pam-arm move`) is described in [real-arm.md](real-arm.md#move-an-object).

## Messages and what they mean

| Message | Do |
|---|---|
| `MuJoCo 4.0.1 not found (looked in: ...) and the download failed` (build) | Unpack the MuJoCo 4.0.1 release into the folder the message names, or set `PAM_MUJOCO` (section 1). |
| `CUDA Toolkit not found (looked in: ...)` (build) | Install the CUDA Toolkit or set `PAM_CUDA` to its folder. |
| `<nvcc> cannot build for sm_<n>` (build) | Install a newer CUDA Toolkit, or set `PAM_CUDA_ARCH` to a generation it knows. |
| `no GPU found by nvidia-smi` (build warning) | The kernels are built for `sm_120`; set `PAM_CUDA_ARCH` for another GPU. |
| `model file <file> not found (looked in: ...)` | `pam-arm models fetch`. |
| `<path>: robot mesh missing` · `sim object mesh missing` · `depth model not found` | `pam-arm models fetch`. |
| `... HTTP 401: gated; accept the license at https://huggingface.co/facebook/sam3 ...` | Section 3, Hugging Face access. |
| `Google Drive refused the download` | Download `AdaPoinTr_PCN.pth` in a browser and use `--src` (section 3). |
| `ONNX Runtime 1.31 or newer not found` · `ONNX Runtime <version> at <path> is older than 1.31` (Linux) | `pam-arm models fetch --only onnxruntime`, or set `ORT_DYLIB_PATH` to a 1.31+ `libonnxruntime.so`. |
| `librealsense 2.59.2 or a newer 2.x is needed, found only 2.58.4 at ...` · `librealsense 2.59.2 not found` | Windows: install the SDK v2.59.2; Linux: build it as in section 5 (or pass `--lib`). |
| `cannot load librealsense: <path>` | Install the RealSense SDK or pass `--lib`. |
| `127.0.0.1:8092 is already in use by PID <n> (<program>) on <address>` | Stop that program (`taskkill /PID <n>`, Linux `kill <n>`) or use another port (`--port`, `--serve <port>`). |
| `rs2_create_device: failed to set power state; your user cannot open the D435: install the RealSense udev rules ...` (Linux) | Run `sudo ./scripts/setup_udev_rules.sh` in the librealsense source folder (it writes `/etc/udev/rules.d/99-realsense-libusb.rules`), then unplug and replug the D435 (section 5). |
| `camera lost for <n> s, trying again every 2 s: ...` | The camera server keeps running and takes the camera back when it answers again (`camera back after <n> s`). If it does not, check the USB cable. |
| `<folder> is in use by another map (PID <n>)` | One map writes a memory folder at a time. Stop that program, or give another `--out`. |
| `the memory in <folder> could not be read ... It was moved to <folder>_unreadable_<time>` | The map started empty; the old files are in the folder it names (the last 5 are kept). |
| `no RealSense camera found` | Check the USB cable; close other programs that use the camera (RealSense Viewer). |
