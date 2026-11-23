//! 프로세스에 ONNX Runtime 환경 하나: 분할·깊이·특징점·사진 벡터(pipeline)와 글 검색(sgview)이 같은 환경에서 세션을 만든다.
//! 세션마다 스레드 수(`with_intra_threads`)는 부르는 쪽이 정한다.

pub fn env() -> &'static ort::environment::Environment {
    static ENV: std::sync::OnceLock<&'static ort::environment::Environment> = std::sync::OnceLock::new();
    // PAM: ONNX Runtime 공유 라이브러리(ORT_DYLIB_PATH, 없으면 ~/pam/models/ort/libonnxruntime.so)
    ENV.get_or_init(|| {
        let p = std::env::var("ORT_DYLIB_PATH")
            .unwrap_or_else(|_| format!("{}/pam/models/ort/libonnxruntime.so", std::env::var("HOME").unwrap_or_default()));
        Box::leak(Box::new(ort::init_from(&p).unwrap_or_else(|e| panic!("onnxruntime {p}: {e}")).with_name("pam").build().expect("onnxruntime")))
    })
}
