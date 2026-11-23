# pam-infer core — 고정 API (v2.6, 2026-11-24)

PAM 의 신경망 추론 바탕. 모델(PE-Core · DINOv3 · SAM 3 · DA3 여러 시점 · SAM 3D)은 safetensors 를 직접 읽어 **직접 짠 CUDA 커널**로만 돈다
(텐서 코어 GEMM, flash 식 주의, 퓨즈드 LN · RoPE · 활성). 언어는 C++17 · CUDA 12.8(sm_120). 파이썬 · TensorRT · cuBLAS 없음.
의존성: CUDA 런타임(+ 드라이버), nvJPEG(프레임 디코드 — 직접 구현으로 바꿀 때까지 유일한 툴킷 라이브러리).

```text
infer/
  CMakeLists.txt        맨 위: core + 있는 모델 폴더(pe/ dino/ sam3/ da3mv/)를 add_subdirectory
  core/                 이 문서의 API — 라이브러리 pam_infer_core(정적)
    include/pam/*.hpp   C++ API
    include/pam/pam_infer.h   C ABI(Rust 가 부르는 유일한 경계)
  pe/ dino/             PE-Core · DINOv3 (core 담당)
  sam3/ da3mv/ sam3d/   SAM 3 · DA3 여러 시점 · SAM 3D Objects(각 담당 에이전트, core 만 씀)
  rust/                 pam-infer-sys: C ABI 바인딩 + 안전한 감싸개
```

빌드: `cmake -S infer -B infer/build -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 -DCMAKE_BUILD_TYPE=Release && cmake --build infer/build -j`.
산출물은 `infer/build/` 하나. Rust 는 `pam-infer-sys/build.rs` 가 이 빌드를 부르고 정적 라이브러리를 링크한다.

## 0. 성능 규칙(모든 모델 · 파이프라인)

1. **직접 구현만**: 모든 연산은 손으로 짠 CUDA 커널(§4 `pam::ops`, 모델 폴더의 퓨즈드 커널). TensorRT · cuBLAS · cuDNN 을 쓰지 않는다.
   모델별 속도 · 정확도는 모델 폴더 `BENCH.md` 에(커널별 시간, CPU 기준 대비 오차).
2. **복사 없음**: 프레임은 JPEG 바이트를 핀드 메모리로 한 번 올려 nvJPEG 로 푼 장치 버퍼(`pam_frame`, §7)를 모든 모델이 그대로 읽는다.
   모델 사이 결과(마스크 · 특징 · 깊이)도 장치에 머문다. 호스트로는 작은 결과(상자 · 점수 · 자세 · 지도 변경분)만 한 번 내린다.
3. **호출 최소**: 프레임당 일을 CUDA 그래프로 잡는다(`pam::Graph`), 커널 수는 퓨전으로 줄이고, 동기화는 프레임 끝 한 번,
   모델마다 스트림 + 이벤트로 겹친다. 메모리는 시작할 때 풀로 잡고(`pam::reserve`) 프레임 중 cudaMalloc 은 없다(풀 안 cudaMallocAsync 만).
4. **측정**: `pam::Prof`(§1) 로 프레임당 커널 launch 수 · H2D/D2H 바이트 · GPU 시간(이벤트) · 벽시계를 내고, 바꿀 때마다 전 · 후를 표로.

## 1. 공통 (`pam/common.hpp`)

| 이름 | 뜻 |
|---|---|
| `PAM_CHECK(cond, fmt, ...)` | 실패하면 `pam::Error`(std::runtime_error) 를 던짐(메시지에 파일:줄). C ABI 경계에서 잡아 문자열로 |
| `PAM_CUDA(call)` | CUDA 호출 검사 |
| `enum class DType { F32, F16, BF16, I64, I32, U8 }`, `dtype_size(DType)` | |
| `pam::log(level, fmt, ...)` | stderr 한 줄(`[pam-infer] …`) |
| `pam::Prof` | 프레임 측정: `prof().launch(n)`(직접 커널이 부를 때 셈), `h2d(bytes)` · `d2h(bytes)`(Tensor upload/download 가 자동으로 셈), `begin(stream)` · `end(stream) -> {launches, h2d, d2h, gpu_ms, wall_ms}` |

## 2. 텐서 (`pam/tensor.hpp`)

```cpp
struct Shape { std::vector<int64_t> d; int64_t numel() const; };
class Tensor {                      // GPU 버퍼(소유) 또는 빌린 보기
 public:
  static Tensor empty(Shape, DType, Stream&);           // 스트림 순서 할당(cudaMallocAsync, 메모리 풀 상한 적용)
  static Tensor view(void* dev, Shape, DType);          // 빌림(해제 안 함)
  void* data(); const Shape& shape(); DType dtype(); size_t bytes();
  void upload(const void* host, Stream&); void download(void* host, Stream&) const;   // 비동기, Stream::sync 로 기다림
  Tensor to(DType, Stream&) const;                      // F32 <-> F16 <-> BF16 변환(커널)
};
class Stream {                      // cudaStream_t 감싸개(비차단 스트림). 모델마다 하나씩 써서 겹쳐 돎
 public: Stream(); cudaStream_t get(); void sync(); };
void set_memory_limit(size_t bytes);  // 프로세스 메모리 풀 상한(cudaMemPoolAttrReleaseThreshold + 할당 거절). 기본 4 GB
void reserve(size_t bytes, Stream&);  // 시작할 때 풀을 미리 채움(이후 cudaMallocAsync 는 OS 할당 없이 풀에서)
class Graph {                         // 프레임 일을 CUDA 그래프로: 처음엔 잡고, 이후엔 같은 모양이면 띄우기만
 public: template <class F> void run(const std::string& key, Stream&, F&& work); };
```

## 3. safetensors (`pam/safetensors.hpp`)

```cpp
class SafeTensors {                 // 파일 mmap(여러 조각 파일은 model.safetensors.index.json 을 따라 열기)
 public:
  static SafeTensors open(const std::string& path_or_dir);
  bool has(const std::string& name) const;
  std::vector<std::string> names(const std::string& prefix = "") const;
  struct Entry { DType dtype; Shape shape; const void* host; size_t bytes; };
  const Entry& at(const std::string& name) const;       // 없으면 PAM_CHECK 실패
  Tensor to_device(const std::string& name, DType as, Stream&) const;   // 형 변환 포함
  std::vector<float> to_f32(const std::string& name) const;            // 호스트 f32(TRT 상수 · 비교용)
};
```
F32 · F16 · BF16 · I64 를 읽는다. `.pt`(pickle)는 읽지 않는다 — safetensors 가 없는 체크포인트는 HF 에 있는 safetensors 를 받는다.

## 4. 직접 연산 (`pam/ops.hpp`, namespace `pam::ops`)

자료는 F16(연산 · 누적 F32), 바이어스 · 감마는 F32. 모두 장치 포인터 · 비동기, **할당 없음**(출력 버퍼는 호출자가 시작할 때 잡음) — 그래서 그대로 `pam::Graph` 로 잡힌다.

| 함수 | 하는 일 |
|---|---|
| `gemm(A, lda, W, bias, C, ldc, out_f32, res, M, N, K, act, s)` | C = act(A·Wᵀ + bias) (+ res). 텐서 코어(WMMA 16×16×16), 64×64 타일. K 는 8 의 배수. `Act::{None, Gelu, GeluTanh, Silu, Relu}` 를 에필로그로 퓨즈 |
| `gemm_ls(…, colscale, …)` | 위 + LayerScale(열마다 곱, 잔차 전) |
| `attention(q, k, v, o, B, H, Nq, Nk, D, scale, s)` · `attention_strided(… Strides …, bias_hnn)` | flash 식(온라인 softmax, 중간 점수 행렬 없음), D ∈ {32, 64, 80, 128}. 간격판은 qkv 한 덩어리 · 머리 나누기 없이 바로 읽음, 가산 bias [H, Nq, Nk] 선택 |
| `layernorm(x, res, res_out, g, b, y, rows, dim, eps, rms, s)` | 잔차 더하기 + LN(또는 RMSNorm) 퓨즈 |
| `rope(x, ld, rows, H, D, cos, sin, interleaved, row_offset, s)` | 제자리, cos/sin [N, D/2] F32(호스트에서 `rope_table_1d/2d` 로 만들어 올림) |
| `patchify` · `add` · `scale_add` · `act` · `l2norm` · `to_f32` · `to_f16` · `gather_rows` · `copy2d` | 조각 묻기(뒤에 gemm), 원소 연산, 행 모으기 |
| `Weights{&st, &stream}.h(name)` · `.f(name)` | safetensors → 장치 F16 · F32(시작할 때 한 번) |

`rope_table_1d(n, dim, theta)` · `rope_table_2d(h, w, dim, theta)` 는 `pam/kernels.cuh` 에(호스트 함수, [2, N, D/2] = cos 다음 sin).
모델의 퓨즈드 커널(예: QKV + RoPE + 머리 나누기 한 번에)은 모델 폴더에 두고, 여러 모델이 쓰게 되면 ops 로 올린다(API.md 고침).

## 5. CUDA 커널 (`pam/kernels.cuh`, 스트림 인자 필수)

| 함수 | 하는 일 |
|---|---|
| `preprocess(const uint8_t* rgb_hwc, int w, int h, int x0, int y0, int cw, int ch, int out_w, int out_h, Resize, const float mean[3], const float std[3], float scale, DType out, void* out_nchw, cudaStream_t)` | 사진(장치 메모리 RGB u8)의 영역을 늘려(`Resize::Bilinear` · `Bicubic` · `Area`) 정규화 NCHW. 배치는 여러 번 불러 이어 씀 |
| `letterbox(...)` | 비율 유지 + 채움색 |
| `decode_jpeg(const uint8_t* jpg, size_t n, Tensor& rgb, Stream&)` | nvJPEG(장치 RGB u8) |
| `layernorm` · `rmsnorm` · `gelu` · `softmax_lastdim` · `l2norm_rows` · `cast` | 엔진 밖 후처리 · 비교용 |
| `attention_ref(q, k, v, out, B, H, Nq, Nk, D, scale, stream)` | 단순 기준 구현(비교용, f32) |
| `rope_apply(x, cos, sin, B, H, N, D, interleaved, stream)` | 기준 구현 |
| `mask_upsample_threshold(const void* logits, int lw, int lh, int ow, int oh, float thr, uint8_t* out, stream)` | 마스크 로짓 → 원래 크기 이진(SAM 3) |

## 6. 비교(parity) 도구 (`pam/parity.hpp`)

`PAMT0001` 텐서 묶음 파일(이름 · dtype · 모양 · 데이터)을 읽고 쓴다. 기준 출력은 저장소 밖에서 한 번 만든 파일을 쓰고, 테스트는
`compare(name, Tensor, ref, atol, rtol) -> {max_abs, cos}` 로 층별 값을 견준다. 기준 파일 · 만든 스크립트는 저장소에 두지 않는다.

## 7. C ABI (`pam/pam_infer.h`) — Rust 경계

```c
// 프레임(장치에 머무는 사진): JPEG 을 핀드 메모리로 한 번 올려 nvJPEG 로 풂. 모든 모델의 *_frame 함수가 같은 버퍼를 읽음
typedef struct pam_frame pam_frame;
pam_frame* pam_frame_jpeg(const uint8_t* jpg, size_t n, char* err, size_t errlen);   // 디코드 끝날 때까지 기다리지 않음(이벤트로 이어짐)
int pam_frame_size(pam_frame*, int* w, int* h);
void pam_frame_free(pam_frame*);
int pam_segment_frame(pam_model*, pam_frame*, int n_prompts, const char* const* prompts, float thr, int track, pam_instance** out, int* n_out);
// 상자 여럿(+ 선택 마스크, 프레임 크기 장치 u8 인스턴스 번호 지도 = pam_segment_frame 이 남긴 것)을 잘라 벡터로
int pam_embed_boxes(pam_model*, pam_frame*, int n, const int* boxes_xyxy, int use_masks, float* out, int dim);
int pam_depth_frames(pam_model*, int n, pam_frame* const* frames, const float* K, const float* T_wc, float* out_depth, float* out_conf);
typedef struct { int launches; long long h2d, d2h; float gpu_ms, wall_ms; } pam_prof;
int pam_last_prof(pam_model*, pam_prof* out);    // 마지막 호출의 측정
```

```c
typedef struct pam_model pam_model;
typedef struct { int device; size_t mem_limit_mb; int fp16; const char* cache_dir; } pam_opts;
// kind: "pe-core" · "dinov3" · "sam3" · "da3mv". 모델 폴더(safetensors · 토크나이저)
pam_model* pam_open(const char* kind, const char* dir, const pam_opts*, char* err, size_t errlen);
void pam_close(pam_model*);
const char* pam_last_error(pam_model*);
// 사진 벡터(PE · DINOv3): rgb = n 장(호스트 RGB u8, 크기 제각각), out[n * dim], 길이 1 로 맞춤
int pam_embed_images(pam_model*, int n, const uint8_t* const* rgb, const int* w, const int* h, float* out, int dim);
// 글 벡터(PE): out[n * dim]
int pam_embed_texts(pam_model*, int n, const char* const* texts, float* out, int dim);
// 토큰 id 로(토큰화는 부르는 쪽): ids[n * ctx]
int pam_embed_token_ids(pam_model*, int n, const int32_t* ids, int ctx, float* out, int dim);
int pam_dim(pam_model*);                         // 벡터 차원
// 분할(SAM 3): 글 프롬프트 여럿 → 인스턴스 목록. 마스크는 원래 크기 이진, 호출자가 pam_free_masks
typedef struct { int prompt; float score; int x0, y0, x1, y1; int track_id; uint8_t* mask; } pam_instance;   // mask: (x1-x0)*(y1-y0)
int pam_segment(pam_model*, const uint8_t* rgb, int w, int h, int n_prompts, const char* const* prompts,
                float thr, int track, pam_instance** out, int* n_out);
void pam_free_masks(pam_instance*, int n);
// 여러 시점 깊이(DA3): n 장, 내부 파라미터 K[n][9](fx 0 cx / 0 fy cy / 0 0 1), 자세 T_wc[n][16](행 우선, OpenCV 카메라 → 세계)
// out_depth[n][h*w](미터, 사진 크기), out_conf 는 NULL 가능
int pam_depth_mv(pam_model*, int n, const uint8_t* const* rgb, int w, int h, const float* K, const float* T_wc,
                 float* out_depth, float* out_conf);
// 스트리밍 깊이(v2.4, DA3 여러 시점): 매 프레임 = 현재 사진 + 모델 안 키프레임 링에서 고른 k-1 장(고르기 · 인코딩 캐시 · 미터 크기는 모델 안).
// K · T_wc 는 현재 사진의 것. out_depth · out_conf 는 NULL 가능(결과는 장치에 남음)
typedef struct { float scale, gpu_ms, wall_ms; int views, keyframe, ring; } pam_depth_step_info;
int pam_depth_step(pam_model*, const uint8_t* rgb, int w, int h, const float* K, const float* T_wc, int k, float* out_depth, float* out_conf,
                   pam_depth_step_info* info);
int pam_depth_step_frame(pam_model*, pam_frame*, const float* K, const float* T_wc, int k, float* out_depth, float* out_conf,
                         pam_depth_step_info* info);   // 장치 프레임판, 모델에 없으면 호스트판으로(경고 한 번)
int pam_depth_reset(pam_model*);
// v2.5: 새 키프레임 기준 · 시점 고르기 설정(0 이하 = 모델 기본)
typedef struct { float kf_min_dist, kf_min_angle_deg, min_baseline, max_dist, max_angle_deg; } pam_depth_stream_opts;
int pam_depth_config(pam_model*, const pam_depth_stream_opts* opts);
```
```c
// 닫힌 물체 메쉬(SAM 3D Objects, kind "sam3d"): 사진 + 그 물체 마스크(사진 크기, 1 = 물체) + 깊이(사진 크기, 미터, OpenCV z,
// 0 = 무효, NULL 가능: 점 지도 조건 · 미터 크기) + K → 메쉬와 카메라 틀 자세(x_cam = R·(scale·v) + t).
// vert_conf[nv]: 0..1(보이는 면 높음, 추정한 뒷면 낮음). face_label[nf]: 1 = 관측 면, 0 = 추정 면(NULL 가능). 호출자가 pam_free_mesh
typedef struct { int nv, nf; float* verts; int* faces; float* vert_conf; float* vert_rgb; float T_cam_obj[16]; float scale;
                 uint8_t* face_label; } pam_mesh;
int pam_object_mesh(pam_model*, const uint8_t* rgb, int w, int h, const uint8_t* mask, const float* depth, const float* K, pam_mesh* out);
void pam_free_mesh(pam_mesh*);
```

돌려주는 int: 0 = 성공, 음수 = 실패(`pam_last_error`). 모든 함수는 모델마다 하나의 CUDA 스트림을 쓰고, 다른 모델과 동시에 불러도 된다(모델 하나를 여러 스레드가 동시에 부르지는 않음).

## 8. 규칙

- v2.6(2026-11-24): 할당 실패(OOM)는 그 호출만 -1(오류 지우고 커널 안 돎), sticky CUDA 오류 뒤에는 모든 호출 -10 · `pam_device_ok()` = 0(부르는 쪽 감시자가 프로세스를 다시 띄움).
- v2.5(2026-11-24): 프로세스 풀 상한은 `pam_open` 마다 가장 큰 값으로(줄이지 않음), `memory_limit()`. `pam_depth_config`(스트리밍 깊이의 새 키프레임 기준 · 시점 고르기) 와 `Model::depth_config` 추가.
- v2.4(2026-11-24): `pam_depth_step` · `pam_depth_step_frame` · `pam_depth_reset`(스트리밍 깊이) 와 `Model::depth_step` · `depth_step_frame` · `depth_reset` 추가.
- v2.3(2026-11-24): `pam_object_mesh` 에 깊이(`depth`, 미터) 인자, `pam_mesh.face_label`(관측/추정 면) 추가. `Model::object_mesh` 도 같게.
- v1.1(2026-11-24): `pam_object_mesh` · `pam_free_mesh` · `Model::object_mesh` 추가(sam3d).
- v2.2(2026-11-24): `ops::gemm_ls`(LayerScale 퓨즈) 추가.
- v2.1(2026-11-24): `pam_embed_token_ids` 추가(PE-Core 글: 토큰화는 Rust tokenizers).
- v2.0(2026-11-24): **TensorRT 제거**(§4 `Net` · `Engine` · plan 캐시 → `pam::ops` 직접 커널 + `pam::Graph`). cuBLAS 링크 제거.
- 각 모델 폴더는 `register_model("kind", factory)` 로 C ABI 에 붙는다(`pam/registry.hpp`: `struct Model { virtual ~Model(); virtual int dim(); virtual int embed_images(...); … }` — 쓰지 않는 기능은 -2).
- core API 를 바꿀 일이 생기면 이 문서를 먼저 고치고(버전 올림), 같은 커밋에 헤더를 바꾼다. 다른 에이전트 폴더는 고치지 않는다.
- 가중치는 `~/pam/models/<kind>/`(git 밖), HF 토큰은 `~/.cache/huggingface/token` 을 쓰되 값은 어디에도 남기지 않는다.
