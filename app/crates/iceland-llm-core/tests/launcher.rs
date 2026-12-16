//! D6 on the PC with fake engines (small Python HTTP servers, as in llm/recipe/tests/test_launch.py):
//! forced failure of candidate 1 falls back to 2, missing requirements skip without a start, smoke failures
//! fall back, nothing starts -> 4, signal forwarding ends the engine and removes the status file.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use iceland_llm_core::launcher::{Config, Launcher, Shared};
use iceland_llm_core::registry::Registry;
use iceland_llm_core::signals;

const OK_ENGINE: &str = r#"#!/usr/bin/env python3
import http.server, json, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
mode = "MODE"
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if mode == "smoke-fail":
            self.send_response(500); self.end_headers(); return
        b = json.dumps({"choices": [{"text": " hi"}], "timings": {"predicted_per_second": 7.5}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"#;
const FAIL_ENGINE: &str = "#!/bin/sh\necho 'fake: cannot open device' >&2\nexit 1\n";

const RECIPE: &str = r#"[recipe]
format = 2
name = "fake2"
use = "coding"
quality_floor = "near"

[model]
repo = "example/Fake"
files = ["fake.gguf"]
sha256 = [""]
paths = ["/nonexistent/iceland-fake-model.gguf"]
quality = "near"
mmproj = ""

[[candidate]]
engine = "bmoe-vk"
requires = ["vulkan.turnip"]
settings = { ctx = 4096, cache_mb = 2000, device_cache_mb = 2000 }

[[candidate]]
engine = "llama-vk"
requires = ["vulkan.turnip"]
settings = { ctx = 4096 }

[[candidate]]
engine = "bmoe-cpu"
requires = []
settings = { ctx = 4096, cache_mb = 2000 }

[guards]
min_mem_available_gib = 1.0
max_swap_mib = 0
"#;

fn python_ok() -> bool {
    std::process::Command::new("python3").arg("-c").arg("pass").status().map(|s| s.success()).unwrap_or(false)
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

struct Env {
    dir: PathBuf,
    port: u16,
}

impl Env {
    fn new(tag: &str) -> Env {
        let dir = std::env::temp_dir().join(format!("iceland-llm-test-{}-{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("conf/recipes")).unwrap();
        std::fs::write(dir.join("conf/recipes/fake2.toml"), RECIPE).unwrap();
        Env { dir, port: free_port() }
    }

    fn engine(&self, bin_dir: &str, binary: &str, script: &str) {
        let d = self.dir.join("lib/bin").join(bin_dir);
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join(binary);
        std::fs::write(&p, script).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn config(&self, prof: &str) -> Config {
        let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/profiles");
        Config {
            name: "fake2".into(),
            lib: self.dir.join("lib"),
            conf: self.dir.join("conf"),
            profile_path: Some(golden.join(format!("{}.json", prof))),
            port: self.port,
            runtime_dir: self.dir.join("run"),
            power_profile: None,
            power_custom: None,
            health_timeout: Duration::from_secs(10),
            status_extra: Default::default(),
        }
    }

    fn status(&self) -> PathBuf {
        self.dir.join("run/iceland-llm/fake2.status.json")
    }
}

impl Drop for Env {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Run the launcher in a thread; wait for the status file, check it, then "send SIGTERM" as the signal thread
/// does and return (status, exit code, skipped engines, attempts).
fn run_until_status(env: &Env, prof: &str) -> (Option<serde_json::Value>, i32, Vec<(String, String)>) {
    let shared = Arc::new(Shared::default());
    let cfg = env.config(prof);
    let sh = shared.clone();
    let h = std::thread::spawn(move || {
        let mut l = Launcher::new(cfg, Registry::embedded().unwrap(), sh);
        let rc = l.run();
        (rc, l.attempts.iter().map(|a| (a.engine.clone(), a.outcome.clone())).collect::<Vec<_>>())
    });
    let t0 = Instant::now();
    let mut st = None;
    while t0.elapsed() < Duration::from_secs(40) && !h.is_finished() {
        if let Ok(t) = std::fs::read_to_string(env.status()) {
            st = serde_json::from_str(&t).ok();
            if st.is_some() {
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    if st.is_some() {
        // the engine answers on its port while it runs
        let (code, _) = iceland_llm_core::http::get(env.port, "/health", Duration::from_secs(5)).unwrap();
        assert_eq!(code, 200);
        shared.on_signal(libc::SIGTERM);
    }
    let (rc, attempts) = h.join().unwrap();
    assert_eq!(shared.child_pid.load(Ordering::SeqCst), 0);
    (st, rc, attempts)
}

#[test]
fn fallback_after_forced_failure() {
    if !python_ok() {
        eprintln!("python3 missing: skipped");
        return;
    }
    let env = Env::new("fallback");
    env.engine("bmoe-vk", "bmoe-server", FAIL_ENGINE);
    env.engine("llama-vk", "llama-server", &OK_ENGINE.replace("MODE", "ok"));
    env.engine("bmoe", "bmoe-server", &OK_ENGINE.replace("MODE", "ok"));
    let (st, rc, attempts) = run_until_status(&env, "plain");
    let st = st.expect("status file");
    assert_eq!(st["engine"], "llama-vk");
    assert!(st["text"].as_str().unwrap().contains("bmoe-vk unavailable: exited rc 1"), "{}", st["text"]);
    assert_eq!(st["text"].as_str().unwrap(), "running on: GPU (bmoe-vk unavailable: exited rc 1)");
    assert_eq!(rc, 128 + libc::SIGTERM, "engine killed by the forwarded SIGTERM");
    assert!(!env.status().exists(), "status file removed");
    assert_eq!(
        attempts,
        vec![("bmoe-vk".to_string(), "fail:exited rc 1".to_string()), ("llama-vk".to_string(), "ok".to_string())]
    );
}

#[test]
fn missing_requirement_skips_without_start() {
    if !python_ok() {
        return;
    }
    let env = Env::new("noturnip");
    env.engine("bmoe-vk", "bmoe-server", FAIL_ENGINE);
    env.engine("llama-vk", "llama-server", FAIL_ENGINE);
    env.engine("bmoe", "bmoe-server", &OK_ENGINE.replace("MODE", "ok"));
    let (st, _rc, attempts) = run_until_status(&env, "no-turnip");
    let st = st.expect("status file");
    assert_eq!(st["engine"], "bmoe-cpu");
    assert!(st["text"].as_str().unwrap().contains("not turnip"));
    assert_eq!(attempts.len(), 1, "GPU engines never started: {:?}", attempts);
}

#[test]
fn smoke_failure_falls_back() {
    if !python_ok() {
        return;
    }
    let env = Env::new("smoke");
    env.engine("bmoe-vk", "bmoe-server", &OK_ENGINE.replace("MODE", "smoke-fail"));
    env.engine("llama-vk", "llama-server", &OK_ENGINE.replace("MODE", "ok"));
    let (st, _rc, attempts) = run_until_status(&env, "plain");
    assert_eq!(st.expect("status")["engine"], "llama-vk");
    assert_eq!(attempts[0].1, "fail:smoke HTTP 500");
}

const NPU_RECIPE: &str = r#"[recipe]
format = 2
name = "fake2"
use = "chat"
quality_floor = "near"

[model]
paths = ["/nonexistent/iceland-fake-model.gguf"]
quality = "near"
mmproj = ""

[[candidate]]
engine = "llama-htp"
requires = ["fastrpc.cdsp", "skel:libggml-htp-v81.so"]
settings = { ctx = 4096 }

[[candidate]]
engine = "llama-cpu"
requires = []
settings = { ctx = 4096 }

[guards]
min_mem_available_gib = 1.0
max_swap_mib = 0
"#;

#[test]
fn npu_candidate_skipped_without_dma_heap() {
    if !python_ok() {
        return;
    }
    // only this test reaches the heap check (no other test here has an NPU candidate)
    std::env::set_var("ICELAND_DMA_HEAP", "/nonexistent/iceland-dma-heap");
    let env = Env::new("dmaheap");
    std::fs::write(env.dir.join("conf/recipes/fake2.toml"), NPU_RECIPE).unwrap();
    env.engine("llama-htp", "llama-server", FAIL_ENGINE); // installed, but must never start
    env.engine("llama", "llama-server", &OK_ENGINE.replace("MODE", "ok"));
    let (st, _rc, attempts) = run_until_status(&env, "plain");
    let st = st.expect("status file");
    assert_eq!(st["engine"], "llama-cpu");
    assert_eq!(
        st["text"].as_str().unwrap(),
        "running on: CPU (llama-htp unavailable: NPU memory heap /dev/dma_heap/system not accessible (user not in group npu?))"
    );
    assert_eq!(attempts, vec![("llama-cpu".to_string(), "ok".to_string())], "llama-htp never started");
}

#[test]
fn nothing_starts() {
    let env = Env::new("nothing");
    let mut l = Launcher::new(env.config("plain"), Registry::embedded().unwrap(), Arc::new(Shared::default()));
    assert_eq!(l.run(), 4);
    assert_eq!(l.skipped.len(), 3);
    assert!(l.skipped[0].why.starts_with("not installed"));
}

#[test]
fn invalid_recipe_is_refused() {
    let env = Env::new("invalid");
    std::fs::write(env.dir.join("conf/recipes/fake2.toml"), RECIPE.replace("max_swap_mib = 0", "max_swap_mib = 64"))
        .unwrap();
    let mut l = Launcher::new(env.config("plain"), Registry::embedded().unwrap(), Arc::new(Shared::default()));
    assert_eq!(l.run(), 3);
}

#[test]
fn kill_helper_refuses_pid_zero() {
    assert!(!signals::kill(0, libc::SIGTERM));
    assert!(!signals::kill(-1, libc::SIGTERM));
}
