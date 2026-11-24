//! `pam e2e [--eps A-B] [--out DIR]`: 끝-끝 확인 하나. 모델마다 짧은 실행(연결 확인) → 녹화 재생으로 기억 쌓기(서버 함께)
//! → API 확인(query · grasp · brief · object · twin · prompts · agent) → 지표(지우개 위치 · 이름 · 중복 · 높이, 지연, GPU 메모리)
//! → 뷰어 캡처 → 표(stdout + <out>/e2e.md). 모듈 기능은 각 모듈 API 를 부르기만 한다.

use serde_json::{Value, json};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const PORT: u16 = 8099;
const FRAME: &str = "~/skillarm/vla/data/real_demo/eraser_1123/ep_000003/rgb_0080.jpg";

fn get(path: &str) -> (u16, f64, Vec<u8>) {
    let t0 = Instant::now();
    let Ok(mut s) = std::net::TcpStream::connect(("127.0.0.1", PORT)) else { return (0, 0.0, vec![]) };
    let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = write!(s, "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    let mut b = vec![];
    let _ = s.read_to_end(&mut b);
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let code = std::str::from_utf8(&b[..b.len().min(16)]).ok().and_then(|h| h.split_whitespace().nth(1)).and_then(|c| c.parse().ok()).unwrap_or(0);
    let body = b.windows(4).position(|w| w == b"\r\n\r\n").map(|i| b[i + 4..].to_vec()).unwrap_or_default();
    (code, ms, body)
}

fn gpu_used_mb(pid: u32) -> Option<u64> {
    let o = std::process::Command::new("nvidia-smi").args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).output().ok()?;
    String::from_utf8_lossy(&o.stdout).lines().find_map(|l| {
        let mut it = l.split(',').map(str::trim);
        (it.next()?.parse::<u32>().ok()? == pid).then(|| it.next()?.parse().ok()).flatten()
    })
}

fn url_enc(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

pub fn main(args: &[String]) {
    let mut eps = "0-5".to_string();
    let mut out = crate::home(&format!("~/pam/data/e2e/{}", crate::source::now() as u64));
    let mut it = args.iter();
    while let Some(k) = it.next() {
        match k.as_str() {
            "--eps" => eps = it.next().cloned().unwrap_or(eps),
            "--out" => out = crate::home(it.next().expect("--out DIR")),
            _ => {}
        }
    }
    // GPU 규칙: 빈 메모리 6 GB 미만이면 시작하지 않음(실시간 서버 우선, 재생 최고 약 5 GB)
    let free_mb = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().lines().next().and_then(|l| l.trim().parse::<u64>().ok()))
        .unwrap_or(0);
    if free_mb < 6000 && std::env::var_os("PAM_E2E_FORCE").is_none() {
        eprintln!("e2e: GPU 빈 메모리 {free_mb} MB < 6000 MB — 나중에(PAM_E2E_FORCE=1 이면 그냥)");
        std::process::exit(2);
    }
    std::fs::create_dir_all(&out).unwrap();
    let mut rows: Vec<(String, String, String)> = vec![];
    let mut row = |a: &str, b: String, c: &str| {
        println!("| {a} | {b} | {c} |");
        rows.push((a.into(), b, c.into()));
    };
    println!("| step | result | ok |\n|---|---|---|");

    // 2) 녹화 재생(동기 키 사진) + 서버
    let mem = out.join("mem");
    let ev = out.join("eval.json");
    let log = std::fs::File::create(out.join("run.log")).unwrap();
    // 빌드가 실행 중에 바이너리를 바꿔 놓으면 current_exe 는 '(deleted)' 라 경로를 다시 씀
    let exe = std::env::current_exe().ok().filter(|p| p.exists()).unwrap_or_else(|| std::fs::canonicalize(std::env::args().next().unwrap()).unwrap_or_else(|_| crate::home("~/pam/target/release/pam")));
    let t = Instant::now();
    let mut child = std::process::Command::new(exe)
        .args(["run", "--ep", "cuda", "--replay", &crate::home("~/skillarm/vla/data/real_demo/eraser_1123").to_string_lossy(), "--eps", &eps])
        .arg("--mem")
        .arg(&mem)
        .arg("--eval")
        .arg(&ev)
        .args(["--serve", &format!("127.0.0.1:{PORT}"), "--hold"])
        .stderr(log)
        .spawn()
        .expect("pam run");
    let mut gpu_peak = 0;
    while !ev.exists() {
        if let Ok(Some(st)) = child.try_wait() {
            row("replay", format!("exited {st}"), "FAIL");
            break;
        }
        gpu_peak = gpu_peak.max(gpu_used_mb(child.id()).unwrap_or(0));
        std::thread::sleep(Duration::from_secs(1));
    }
    std::thread::sleep(Duration::from_secs(2));
    let r: Value = std::fs::read(&ev).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    row("replay", format!("eps {eps}, {:.0} s, GPU peak {gpu_peak} MB", t.elapsed().as_secs_f64()), if r.is_null() { "FAIL" } else { "ok" });

    // 3) API
    let mut top = 0u64;
    for (name, path) in [
        ("query en", "/api/query?q=eraser&k=3".to_string()),
        ("query ko", format!("/api/query?q={}&k=3", url_enc("지우개"))),
        ("grasp", "/api/grasp".into()),
        ("brief", "/api/brief?budget=300".into()),
        ("twin scene", "/api/twin/scene".into()),
        ("prompts", "/api/prompts".into()),
        ("agent", format!("/api/chat?sid=e2e&msg={}", url_enc("지우개 어디 있어?"))),
    ] {
        let (code, ms, body) = get(&path);
        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        if name == "query en" {
            top = v["candidates"][0]["id"].as_u64().unwrap_or(0);
        }
        let brief = String::from_utf8_lossy(&body[..body.len().min(80)]).replace('\n', " ").replace('|', "/");
        row(&format!("API {name}"), format!("{code}, {ms:.1} ms, {brief}"), if code == 200 { "ok" } else { "FAIL" });
    }
    let (code, ms, _) = get(&format!("/api/object/{top}"));
    row("API object", format!("O{top}: {code}, {ms:.1} ms"), if code == 200 { "ok" } else { "FAIL" });
    // 물리 계획(pam-physics pp_plan): 지우개를 5 cm 옆으로
    // 대상: 책상 위 물체 중 질의 1 위(쥔 물체는 계획 대상이 아님 → 장면의 첫 물체)
    let (_, _, sc) = get("/api/twin/scene");
    let sc: Value = serde_json::from_slice(&sc).unwrap_or(Value::Null);
    let pid = sc["objects"].as_array().and_then(|a| a.iter().find(|o| o["id"].as_u64() == Some(top) && o["state"] != "held").or_else(|| a.iter().find(|o| o["state"] != "held"))).and_then(|o| o["id"].as_u64()).unwrap_or(top);
    let (code, ms, body) = get(&format!("/api/twin/plan?id={pid}"));
    let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let st: Vec<String> = v["candidates"].as_array().map(|a| a.iter().map(|c| format!("{}({:.0} us)", c["status"].as_str().unwrap_or("?"), c["time_us"].as_array().map(|t| t.iter().filter_map(|x| x.as_f64()).sum::<f64>()).unwrap_or(0.0))).collect()).unwrap_or_default();
    row("API twin plan", format!("{code}, {ms:.1} ms, O{pid} best {}, {:?}, map points {} {}", v["best"], st, v["pointmap"]["points"], v["error"].as_str().unwrap_or("")), if code == 200 && v["error"].is_null() { "ok" } else { "FAIL" });
    // 계획 성공 지표: 책상 위 굳은 물체마다 계획해서 통과(best ≥ 0) 몫
    let ids: Vec<u64> = sc["objects"].as_array().map(|a| a.iter().filter(|o| o["state"] != "held").filter_map(|o| o["id"].as_u64()).collect()).unwrap_or_default();
    let (mut okn, mut tried) = (0, 0);
    for id in &ids {
        let (_, _, b) = get(&format!("/api/twin/plan?id={id}"));
        let v: Value = serde_json::from_slice(&b).unwrap_or(Value::Null);
        if v["candidates"].is_array() {
            tried += 1;
            if v["best"].as_i64().is_some_and(|x| x >= 0) {
                okn += 1;
            }
        }
    }
    row("twin plan success", format!("{okn}/{tried} desk objects have a passing plan"), "");

    // 4) 지표(평가 파일)
    let lc = &r["location_err_cm"];
    row("eraser nearest", format!("median {:.2} cm, within 2 cm {}", lc["nearest_median"].as_f64().unwrap_or(f64::NAN), lc["nearest_within_2cm"]), "");
    row("eraser query", format!("en within 2 cm {}, ko {}", lc["query_en_within_2cm"], lc["query_ko_within_2cm"]), "");
    row("eraser name", format!("share {}, duplicates {}, confirmed objects {}", r["name_eraser_share"], r["eraser_duplicates"], r["objects_confirmed"]), "");
    row("re-id", format!("distinct ids {}", r["reid"]["distinct_ids"]), if r["reid"]["distinct_ids"].as_u64() == Some(1) { "ok" } else { "check" });
    row("grasp relative", r["grasp_relative"].to_string(), "");
    let s = &r["stats"];
    row("frame latency", format!("p50 {} ms, p95 {} ms", s["proc_ms_p50"], s["proc_ms_p95"]), "");
    let objs: Value = std::fs::read(mem.join("objects.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    let er = objs["objects"].as_array().and_then(|a| a.iter().find(|o| o["id"].as_u64() == Some(top)).cloned()).unwrap_or(Value::Null);
    row("eraser height / mesh", format!("{:.1} mm, mesh {}", er["size"][2].as_f64().unwrap_or(0.0) * 1e3, er["mesh"].get("n_faces").map(|x| x.to_string()).unwrap_or("none".into())), "");
    let meshes = objs["objects"].as_array().map(|a| a.iter().filter(|o| !o["mesh"].is_null()).count()).unwrap_or(0);
    row("meshes", format!("{meshes} objects with a SAM 3D mesh"), "");

    // 5) 뷰어 캡처
    let png = out.join("viewer.png");
    let ud = out.join("chrome");
    let ok = std::process::Command::new("timeout")
        .args(["90", "google-chrome", "--headless=new", "--no-first-run", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--hide-scrollbars", "--window-size=1400,860", "--virtual-time-budget=15000"])
        .arg(format!("--user-data-dir={}", ud.display()))
        .arg(format!("--screenshot={}", png.display()))
        .arg(format!("http://127.0.0.1:{PORT}/"))
        .output()
        .is_ok();
    let _ = std::fs::remove_dir_all(&ud);
    row("viewer capture", png.display().to_string(), if ok && png.exists() { "ok" } else { "FAIL" });
    let _ = child.kill();
    let _ = child.wait();

    // 6) 모델 연결 확인: 각 모듈 API 를 한 번씩(재생 프로세스가 끝난 뒤: 이 프로세스의 GPU 풀이 재생과 겹치지 않게)
    let models = crate::home("~/pam/models");
    let jpg = std::fs::read(crate::home(FRAME)).expect("e2e 사진");
    let (rgb, w, h) = crate::pipe::decode(&jpg).unwrap();
    let t = Instant::now();
    match vision::sam3::Sam3::new(&models.join("sam3"), &crate::home("~/pam/vocab/sam3_prompts.txt"), 0.4).and_then(|mut s| s.run(&rgb, w, h)) {
        Ok(d) => row("SAM 3 segment", format!("{} instances, {:.0} ms (with load)", d.len(), t.elapsed().as_secs_f64() * 1e3), if d.is_empty() { "FAIL" } else { "ok" }),
        Err(e) => row("SAM 3 segment", e, "FAIL"),
    }
    let t = Instant::now();
    let pe = vision::text::TextEnc::load(&models.join("pe-core-l14-336"), 1).and_then(|tx| tx.encode("eraser").map(|v| v.len()));
    row("PE-Core text", format!("{:?}, {:.0} ms", pe, t.elapsed().as_secs_f64() * 1e3), if pe.as_ref().is_ok_and(|n| *n == memory::DIM) { "ok" } else { "FAIL" });
    let t = Instant::now();
    let dn = vision::dino::Dino::new(&models.join("dinov3-vitb16")).and_then(|mut d| d.run_images(&[(rgb.clone(), w, h)]));
    row("DINOv3 image", format!("{:?} dims, {:.0} ms", dn.as_ref().map(|v| v[0].len()), t.elapsed().as_secs_f64() * 1e3), if dn.is_ok() { "ok" } else { "FAIL" });
    let t = Instant::now();
    let robot = crate::load_robot();
    let intr = robot.intrinsics(w, h);
    let kk = [intr.f as f32, 0.0, intr.cx as f32, 0.0, intr.fy as f32, intr.cy as f32, 0.0, 0.0, 1.0];
    let eye: [f32; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    match pam_infer::Model::open("da3mv", models.join("da3/DA3-LARGE").to_str().unwrap(), vision::GPU_MEM_MB, "").and_then(|mut m| m.depth_step(&rgb, w, h, &kk, &eye, 4)) {
        Ok((d, _, i)) => {
            let mut z: Vec<f32> = d.iter().copied().filter(|x| *x > 0.0).collect();
            z.sort_by(|a, b| a.total_cmp(b));
            row("DA3 depth_step", format!("median {:.3} m, {:.0} ms gpu, {:.0} ms with load", z.get(z.len() / 2).unwrap_or(&0.0), i.gpu_ms, t.elapsed().as_secs_f64() * 1e3), "ok")
        }
        Err(e) => row("DA3 depth_step", e, "not connected"),
    }
    let t = Instant::now();
    let mask: Vec<u8> = (0..w * h).map(|i| u8::from((i % w).abs_diff(w / 2) < 40 && (i / w).abs_diff(h / 2) < 40)).collect();
    let depth = vec![0.25f32; w * h];
    match pam_infer::Model::open("sam3d", models.join("sam3d").to_str().unwrap(), vision::GPU_MEM_MB, "").and_then(|mut m| m.object_mesh(&rgb, w, h, &mask, Some(&depth), &kk)) {
        Ok(m) => row("SAM 3D object_mesh", format!("{} faces, measured {}, {:.0} ms with load", m.faces.len(), m.face_label.iter().filter(|&&x| x != 0).count(), t.elapsed().as_secs_f64() * 1e3), "ok"),
        Err(e) => row("SAM 3D object_mesh", e, "FAIL"),
    }

    let mut md = String::from("| step | result | ok |\n|---|---|---|\n");
    for (a, b, c) in &rows {
        md.push_str(&format!("| {a} | {b} | {c} |\n"));
    }
    std::fs::write(out.join("e2e.md"), &md).unwrap();
    let fails = rows.iter().filter(|r| r.2 == "FAIL").count();
    println!("\n{} → {}  (FAIL {fails})", out.display(), out.join("e2e.md").display());
    let _ = json!(null);
    let _: Option<PathBuf> = None;
    let _ = Path::new("");
    if fails > 0 {
        std::process::exit(1);
    }
}
