//! `ondevice --help`: 명령 · 인자 전부를 한 화면에(인자를 고치면 여기도 함께 고친다)

pub const HELP: &str = "\
ondevice: object memory, point map and viewer from a camera stream (docs/setup.md)

USAGE
  ondevice --stream <file|-> --out <dir> [options]     scene stream (MMF1) from a file or a pipe (pam-arm)
  ondevice --tum <folder> --out <dir> [options]        TUM RGB-D folder
  ondevice --slam \"<slam args>\" --out <dir> [options]  run the tracker in the same process (ondevice slam --help)
  ondevice view <memory dir> [viewer args]             viewer server only
  ondevice slam <slam args>                            tracker only
  ondevice --embed-check <model> <photo dir> <vector file>  check photo vectors on the NPU (board)
  pam-arm live                                         live desk map from the real arm in one command (pam-arm live --help)

INPUT
  --stream <file|->      scene stream; '-' = standard input
  --tum <folder>         TUM RGB-D sequence; with --score also A,B,C: sequences that begin alike are replayed together,
                         the common part once, results in <out>/<folder name>
  --slam \"<args>\"        tracker arguments, scenes passed in memory
  --gt <file>            TUM-format poses for --tum
  --stream-rate R        replay a stream file at R x its recorded speed (0 = as fast as possible, default 0)
  --score                with --tum: write only what the benchmark scorer reads (map_timeline.csv, events.jsonl); no viewer files, no point map
  --no-drop              never drop a scene when the stream runs ahead (replays give the same result every time)
  --live R               TUM input at R x real time
  --loop                 start again when the input ends
  --no-skip              keep near-duplicate frames
  --every N              map every N-th frame (default: every frame of an arm stream, 5 otherwise)

OUTPUT
  --out <dir>            memory folder (required): view.json, objects/, point map chunks
  --serve \"<port> [viewer args]\"  viewer in the same process (e.g. --serve 8092); viewer args: --bind <addr>,
                         --search-model <dir>, --vocab <file>
  --serve-exit           end the viewer when the input ends
  --save-every S         with --serve, write the memory folder every S seconds (default 10, 0 = only at the end)
  --quiet                fewer log lines

MAP
  --floor-z m            desk height in the world z of the stream (arm streams: -0.015); on an arm stream the desk
                         surface is then measured from depth and the measured height is used (docs/objects.md)
  --arm-z m              the arm base stands this much above its model place (calibration base_z_m; only the drawn arm)
  --scene-vox m          point map cell (default 0.01; desk: 0.001 live, 0.002 sim)
  --min-depth m          nearest depth used (default 0.2; wrist camera: 0.1)
  --max-depth m          farthest depth used (default 4.0; desk: 1.2)
  --pts-depth m          farthest depth for the point map (default 4.0)
  --pts-obs N            frames a point-map cell must be seen in (default 2)
  --scene-step N         pixel step of the point map (default 4)
  --scene-every N        scene graph every N keyframes (default 10)
  --rebuild-every S      rebuild moved map nodes at most every S seconds (default 5, 0 = only at the end)
  --kf-store-mb MB       memory for kept keyframes

MODELS (found in $ONDEVICE_MODELS or the repository's models/; `pam-arm models` lists them)
  --seg <model>          segmenter: a SAM 3 model folder (default models/sam3, behind RADIO), none, or a .dxnn (board)
  --conf X               mask score threshold of the board segmenter (default 0.35)
  --embed <radio|off>    object vectors for names and search (default radio; the board takes a .dxnn photo encoder)
  --embed-jobs K         photo vector jobs in flight (board, default 3)
  --vocab <file>         name vectors (default vocab/siglip2-g/indoor.voc)
  --structural <file>    wall / floor / ceiling vectors (default vocab/siglip2-g/structural.voc)
  --follow <w>x<h>       follow the objects on every camera frame between masks: the segmenter's RADIO at this small size (e.g. 320x240; off by default)
  --vit <safetensors|off>  identity backbone (default models/radio/C-RADIOv4-SO400M/model.safetensors)
  --complete <safetensors|off>  shape completion (default models/complete/adapointr_pcn.safetensors)
  --complete-yaws N      completion yaw hypotheses (default 4, 1-8)

THREADS AND TIMING
  --pool N               worker pool size (default 3, 8 with --tum)
  --threads <auto|none|role=nice[:core],...>  thread priority and cores (default auto)
  --rt <roles>           SCHED_FIFO roles (Linux, needs permission)
  --mlock                lock the loaded memory
  --npu-jobs K           NPU jobs in flight (board, default 4)
  --npu-wake <thread|callback>  NPU completion signal (board)
  --slow F               board emulation: slow worker threads by F
  --seg-cache <dir>      keep segmentation results (masks, identity features) per photo, or reuse them without a GPU
  --seg-cpu-ms M         board emulation: CPU time per cached segmentation
  --no-thermal           turn the thermal guard off (board); --thermal-cpu C, --thermal-npu C,
                         --thermal-file F, --thermal-npu-file F, --thermal-every S

ENVIRONMENT
  ONDEVICE_MODELS        model folder searched first
  PAM_GPU_MEM_MB         GPU memory pool limit of this process
  ORT_DYLIB_PATH         ONNX Runtime library (Linux; found automatically otherwise, docs/setup.md)

  -h, --help             this text
";
