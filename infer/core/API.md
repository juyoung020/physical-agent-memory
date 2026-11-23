# pam-infer core — 고정 API (v1.2, 2026-11-24)

PAM 의 신경망 추론 바탕. 모델(PE-Core · DINOv3 · SAM 3 · DA3 여러 시점)은 safetensors 를 직접 읽어 TensorRT 네트워크 정의 API(FP16)
또는 직접 짠 CUDA 커널로 돈다. 언어는 C++17 · CUDA 12.8(sm_120), TensorRT 10.16. 파이썬 없음.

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

빌드: `cmake -S infer -B infer/build -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCMAKE_BUILD_TYPE=Release && cmake --build infer/build -j`.
산출물은 `infer/build/` 하나. Rust 는 `pam-infer-sys/build.rs` 가 이 빌드를 부르고 정적 라이브러리를 링크한다.

## 0. 성능 규칙(모든 모델 · 파이프라인)

1. **직접 구현이 기본**: 핵심 연산은 손으로 짠 퓨즈드 CUDA 커널(전처리+정규화, QKV+RoPE, flash 식 주의, MLP+GELU, LayerNorm+잔차).
   TensorRT(§4)는 같은 블록을 직접 커널과 벤치해 더 빠를 때만 쓰고, 그 비교표를 모델 폴더 `BENCH.md` 에 남긴다.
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

## 4. TensorRT 빌더 (`pam/trt.hpp`)

```cpp
class Net {                         // INetworkDefinition(명시적 배치, strongly typed 아님) 감싸개. 가중치는 SafeTensors 에서 상수로
 public:
  Net(const SafeTensors& w, bool fp16 = true);
  using T = nvinfer1::ITensor*;
  T input(const char* name, DType, Shape dims);          // -1 = 동적 축(아래 profile 로 범위)
  void output(T, const char* name);
  T weight(const std::string& name);                     // 상수 텐서(F32 로 읽어 fp16 빌드면 F16 상수)
  // 기본 층(이름은 safetensors 접두사, 예 "blocks.3.attn")
  T linear(T x, const std::string& prefix, bool bias = true);            // x[..., in] · W[out, in]ᵀ + b
  T layernorm(T x, const std::string& prefix, float eps = 1e-6f);       // weight/bias
  T rmsnorm(T x, const std::string& prefix, float eps = 1e-6f);
  T conv2d(T x, const std::string& prefix, int stride, int pad, int groups = 1);
  T gelu(T x, bool tanh_approx = false); T silu(T); T relu(T); T sigmoid(T);
  T add(T, T); T mul(T, T); T scale(T, float); T matmul(T a, T b, bool ta = false, bool tb = false);
  T softmax(T x, int axis);
  T reshape(T, Shape); T transpose(T, std::vector<int> perm); T slice(T, int axis, int64_t start, int64_t len);
  T concat(std::vector<T>, int axis); T mean(T x, int axis, bool keep);
  // 주의(attention): q,k,v [B, H, N, D]. TensorRT 10 의 IAttention(지원되면, 융합 커널) 또는 matmul-softmax-matmul. mask 는 가산 [B,1|H,Nq,Nk]
  T attention(T q, T k, T v, float scale, T mask = nullptr);
  // RoPE: x [B, H, N, D]; cos/sin 표는 호출자가 만든 상수 [N, D/2](1D 또는 2D 축별, rope_table_* 로)
  T rope(T x, T cos, T sin, bool interleaved);
  T constant(const std::vector<float>& v, Shape s);
  void profile(const char* input, Shape min, Shape opt, Shape max);    // 동적 축 범위
  class Engine build(const std::string& cache_path, size_t workspace_mb = 1024);   // cache_path 에 plan 이 있고 가중치 · 빌더 버전이 같으면 읽기만
};
class Engine {
 public:
  void set_input(const char* name, const Tensor&);       // 동적이면 모양도 이 텐서에서
  Tensor& output(const char* name);                      // run 뒤 유효(엔진이 소유, 다음 run 이 덮음)
  void run(Stream&);                                     // enqueueV3. 같은 모양 반복이면 CUDA 그래프로 잡아 다시 부름
};
std::vector<float> rope_table_1d(int n, int dim, float theta);           // [n, dim/2] cos, sin 을 이어 붙임
std::vector<float> rope_table_2d(int h, int w, int dim, float theta);    // 축별(행 · 열 절반씩), DINOv3 · SAM 3 용
```
plan 캐시 열쇠 = 가중치 파일 크기 · 수정 시각 + 네트워크 서명(층 목록 해시) + TensorRT 버전. 캐시 폴더 기본 `~/pam/models/.trt/`.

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
```
```c
// 닫힌 물체 메쉬(SAM 3D Objects, kind "sam3d"): 사진 + 그 물체 마스크(사진 크기, 1 = 물체) + K → 메쉬와 카메라 틀 자세(크기는 모델 단위,
// 미터 맞춤은 PAM 이 보이는 점으로). vert_conf[nv]: 0..1(보이는 면 높음, 추정한 뒷면 낮음). 호출자가 pam_free_mesh
typedef struct { int nv, nf; float* verts; int* faces; float* vert_conf; float* vert_rgb; float T_cam_obj[16]; float scale; } pam_mesh;
int pam_object_mesh(pam_model*, const uint8_t* rgb, int w, int h, const uint8_t* mask, const float* K, pam_mesh* out);
void pam_free_mesh(pam_mesh*);
```

돌려주는 int: 0 = 성공, 음수 = 실패(`pam_last_error`). 모든 함수는 모델마다 하나의 CUDA 스트림을 쓰고, 다른 모델과 동시에 불러도 된다(모델 하나를 여러 스레드가 동시에 부르지는 않음).

## 8. 규칙

- v1.1(2026-11-24): `pam_object_mesh` · `pam_free_mesh` · `Model::object_mesh` 추가(sam3d).
- 각 모델 폴더는 `register_model("kind", factory)` 로 C ABI 에 붙는다(`pam/registry.hpp`: `struct Model { virtual ~Model(); virtual int dim(); virtual int embed_images(...); … }` — 쓰지 않는 기능은 -2).
- core API 를 바꿀 일이 생기면 이 문서를 먼저 고치고(버전 올림), 같은 커밋에 헤더를 바꾼다. 다른 에이전트 폴더는 고치지 않는다.
- 가중치는 `~/pam/models/<kind>/`(git 밖), HF 토큰은 `~/.cache/huggingface/token` 을 쓰되 값은 어디에도 남기지 않는다.
