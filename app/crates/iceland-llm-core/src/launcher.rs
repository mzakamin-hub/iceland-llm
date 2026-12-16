//! Launcher (D6, port of `launch.py`): run a format 2 recipe's candidates in order, with fallback.
//!
//! For each candidate: requirements against the cached device profile (missing -> skip; unknown -> try),
//! engine arguments from [`crate::recipe::candidate_args`], start, wait for `/health`, a 4-token smoke
//! completion, the memory guard. The first that passes keeps running under this process (signals are
//! forwarded; our exit code is the engine's). A status file tells the studio what runs:
//! "running on: GPU (NPU unavailable: no extended maps on this boot)".
//!
//! Not ported yet: the `measured.db` row per attempt (SQLite, shared with the Python tools). The attempts are
//! kept in [`Launcher::attempts`]; TODO(phase 2): write them to `measured.db` (no prompts, outputs or
//! identifiers, as in `measured.py`).

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::json;
use toml::Table;

use crate::profile::{requirement, Req};
use crate::pyish::num;
use crate::recipe::{self, RecipeError};
use crate::registry::{Engine, Registry};
use crate::{http, signals};

pub const SMOKE_TIMEOUT: Duration = Duration::from_secs(120);
pub const DEFAULT_HEALTH_TIMEOUT: Duration = Duration::from_secs(900); // big models load for minutes
const HEALTH_POLL: Duration = Duration::from_millis(250);
const STOP_GRACE: Duration = Duration::from_secs(20);

pub fn log(msg: &str) {
    eprintln!("iceland-llm: {}", msg);
}

/// `ICELAND_LLM_HEALTH_TIMEOUT` (seconds) or 900 s.
pub fn health_timeout_from_env() -> Duration {
    std::env::var("ICELAND_LLM_HEALTH_TIMEOUT")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(Duration::from_secs_f64)
        .unwrap_or(DEFAULT_HEALTH_TIMEOUT)
}

fn chip_name(c: &str) -> &str {
    match c {
        "cpu" => "CPU",
        "gpu" => "GPU",
        "npu" => "NPU",
        other => other,
    }
}

/// The system DMA heap the NPU's rpcmem allocates from (group npu, udev rule 64-fastrpc-npu-dma-heap).
pub const DMA_HEAP: &str = "/dev/dma_heap/system";

/// `npu_heap_ok`: true when this process may open the DMA heap read-write. Without it rpcmem falls back to
/// FastRPC's 32-bit window and buffers of a few hundred MiB (a 4096-ctx KV cache) fail. The path is
/// `path`, else `ICELAND_DMA_HEAP`, else [`DMA_HEAP`].
pub fn npu_heap_ok(path: Option<&Path>) -> bool {
    let p = match path {
        Some(p) => p.to_path_buf(),
        None => std::env::var_os("ICELAND_DMA_HEAP").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(DMA_HEAP)),
    };
    std::fs::OpenOptions::new().read(true).write(true).open(p).is_ok()
}

/// MemAvailable in GiB from /proc/meminfo.
pub fn mem_available_gib() -> Option<f64> {
    let t = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = t.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / (1u64 << 20) as f64)
}

/// Peak RSS (VmHWM) of a process in MiB.
pub fn peak_rss_mib(pid: u32) -> Option<f64> {
    let t = std::fs::read_to_string(format!("/proc/{}/status", pid)).ok()?;
    let line = t.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1024.0)
}

/// Python's `returncode`: the exit code, or minus the signal number.
pub fn returncode(st: ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    st.code().unwrap_or_else(|| -st.signal().unwrap_or(0))
}

/// State shared with the signal thread: the running engine and the signal that asked us to stop.
#[derive(Debug, Default)]
pub struct Shared {
    pub child_pid: AtomicI32,
    pub stop_signal: AtomicI32,
}

impl Shared {
    /// What the signal thread does: remember the signal and pass it on to the engine.
    pub fn on_signal(&self, sig: i32) {
        self.stop_signal.store(sig, Ordering::SeqCst);
        signals::kill(self.child_pid.load(Ordering::SeqCst), sig);
    }

    pub fn stopping(&self) -> Option<i32> {
        match self.stop_signal.load(Ordering::SeqCst) {
            0 => None,
            s => Some(s),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub name: String,
    pub lib: PathBuf,
    pub conf: PathBuf,
    pub profile_path: Option<PathBuf>,
    pub port: u16,
    pub runtime_dir: PathBuf,
    pub power_profile: Option<String>,
    pub power_custom: Option<Table>,
    pub health_timeout: Duration,
    /// Extra keys for the status file (e.g. the API front's addresses).
    pub status_extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Skip {
    pub engine: String,
    pub why: String,
}

/// One start attempt (what `measured.db` will get).
#[derive(Debug, Clone, PartialEq)]
pub struct Attempt {
    pub engine: String,
    pub outcome: String,
    pub tg_tok_s: Option<f64>,
    pub rss_mib: Option<f64>,
}

pub struct Launcher {
    pub cfg: Config,
    reg: Registry,
    prof: Option<serde_json::Value>,
    pub skipped: Vec<Skip>,
    pub attempts: Vec<Attempt>,
    shared: Arc<Shared>,
}

/// Recipe names: `[A-Za-z0-9._+-]+` (they become file names).
pub fn name_ok(name: &str) -> bool {
    !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || "._+-".contains(c)) && name != "." && name != ".."
}

fn is_executable(p: &Path) -> bool {
    std::fs::metadata(p).map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0).unwrap_or(false)
}

/// Stop an engine: SIGINT, `grace` to exit, then SIGKILL.
pub fn stop_child(child: &mut Child, grace: Duration) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    signals::kill(child.id() as i32, libc::SIGINT);
    let t0 = Instant::now();
    while t0.elapsed() < grace {
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let _ = child.kill();
    let _ = child.wait();
}

impl Launcher {
    pub fn new(cfg: Config, reg: Registry, shared: Arc<Shared>) -> Self {
        let prof = cfg.profile_path.as_ref().filter(|p| p.exists()).and_then(|p| {
            match std::fs::read_to_string(p).map_err(|e| e.to_string()).and_then(|t| {
                serde_json::from_str::<serde_json::Value>(&t).map_err(|e| e.to_string())
            }) {
                Ok(v) => Some(v),
                Err(e) => {
                    log(&format!("profile {}: {} (requirements not checked)", p.display(), e));
                    None
                }
            }
        });
        Launcher { cfg, reg, prof, skipped: Vec::new(), attempts: Vec::new(), shared }
    }

    pub fn status_path(&self) -> PathBuf {
        self.cfg.runtime_dir.join("iceland-llm").join(format!("{}.status.json", self.cfg.name))
    }

    pub fn recipe_path(&self) -> PathBuf {
        self.cfg.conf.join("recipes").join(format!("{}.toml", self.cfg.name))
    }

    pub fn recipe(&self) -> Result<Table, RecipeError> {
        recipe::load_path(&self.recipe_path())
    }

    fn skip(&mut self, engine: &str, why: impl Into<String>) {
        self.skipped.push(Skip { engine: engine.to_owned(), why: why.into() });
    }

    /// The status text: "running on: GPU (bmoe-vk unavailable: exited rc 1)".
    pub fn status_text(&self, eng: &Engine) -> String {
        let why = self
            .skipped
            .iter()
            .map(|s| format!("{} unavailable: {}", s.engine, s.why))
            .collect::<Vec<_>>()
            .join("; ");
        format!("running on: {}{}", chip_name(eng.decode_chip()), if why.is_empty() { String::new() } else { format!(" ({})", why) })
    }

    fn write_status(&self, eng: &Engine, pid: u32) -> std::io::Result<()> {
        let path = self.status_path();
        std::fs::create_dir_all(path.parent().expect("has parent"))?;
        let since = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let mut st = json!({
            "recipe": self.cfg.name, "engine": eng.id, "pid": pid, "port": self.cfg.port,
            "chips": {"prefill": eng.prefill_chip(), "decode": eng.decode_chip()},
            "text": self.status_text(eng),
            "skipped": self.skipped.iter().map(|s| json!({"engine": s.engine, "why": s.why})).collect::<Vec<_>>(),
            "since": since,
        });
        if let Some(o) = st.as_object_mut() {
            for (k, v) in &self.cfg.status_extra {
                o.insert(k.clone(), v.clone());
            }
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&st).unwrap_or_default())?;
        std::fs::rename(&tmp, &path)?;
        log(&self.status_text(eng));
        Ok(())
    }

    fn wait_health(&self, child: &mut Child) -> Option<String> {
        let t0 = Instant::now();
        while t0.elapsed() < self.cfg.health_timeout {
            if let Some(sig) = self.shared.stopping() {
                return Some(format!("stopped by signal {}", sig));
            }
            match child.try_wait() {
                Ok(Some(st)) => return Some(format!("exited rc {}", returncode(st))),
                Ok(None) => {}
                Err(e) => return Some(format!("wait: {}", e)),
            }
            if let Ok((200, _)) = http::get(self.cfg.port, "/health", Duration::from_secs(2)) {
                return None;
            }
            std::thread::sleep(HEALTH_POLL);
        }
        Some(format!("no /health after {:.0} s", self.cfg.health_timeout.as_secs_f64()))
    }

    /// The 4-token smoke completion -> (error, tg tok/s).
    pub fn smoke(port: u16) -> (Option<String>, Option<f64>) {
        let body = json!({"prompt": "Hello", "max_tokens": 4, "temperature": 0});
        let (st, b) = match http::post_json(port, "/v1/completions", &body, SMOKE_TIMEOUT) {
            Ok(r) => r,
            Err(e) => return (Some(format!("smoke: {}", e)), None),
        };
        if st >= 400 {
            return (Some(format!("smoke HTTP {}", st)), None);
        }
        let Ok(d) = serde_json::from_slice::<serde_json::Value>(&b) else {
            return (Some("smoke: no JSON".into()), None);
        };
        if !d.get("choices").and_then(|c| c.as_array()).map(|a| !a.is_empty()).unwrap_or(false) {
            return (Some("smoke: no choices".into()), None);
        }
        (None, d.get("timings").and_then(|t| t.get("predicted_per_second")).and_then(|v| v.as_f64()))
    }

    /// Start candidate `i`; the running engine, or `None` with the reason in `skipped`.
    pub fn try_candidate(&mut self, doc: &Table, i: usize) -> Option<(Child, Engine)> {
        let cand = doc.get("candidate").and_then(|c| c.as_array()).and_then(|a| a.get(i))?.as_table()?.clone();
        let eid = cand.get("engine").and_then(|v| v.as_str()).unwrap_or("").to_owned();
        let Some(eng) = self.reg.get(&eid).cloned() else {
            self.skip(&eid, "not in the registry");
            return None;
        };
        if let Some(prof) = &self.prof {
            let miss: Vec<String> = eng
                .requires
                .iter()
                .map(|r| requirement(prof, r))
                .filter(|(st, _)| *st == Req::Missing)
                .map(|(_, why)| why)
                .collect();
            if !miss.is_empty() {
                let why = miss.join("; ");
                log(&format!("skip {}: {}", eng.id, why));
                self.skip(&eng.id, why);
                return None;
            }
        }
        let cmd = match recipe::candidate_args(
            doc,
            i,
            self.cfg.port,
            &self.reg,
            self.cfg.power_profile.as_deref(),
            self.cfg.power_custom.as_ref(),
        ) {
            Ok(c) => c,
            Err(e) => {
                log(&format!("skip {}: {}", eng.id, e));
                self.skip(&eng.id, e.0);
                return None;
            }
        };
        if cmd.env.contains_key("GGML_HEXAGON_OPPOLL") && !npu_heap_ok(None) {
            // the reference names the default path even when ICELAND_DMA_HEAP overrides it
            let why = format!("NPU memory heap {} not accessible (user not in group npu?)", DMA_HEAP);
            log(&format!("skip {}: {}", eng.id, why));
            self.skip(&eng.id, why);
            return None;
        }
        let d = self.cfg.lib.join("bin").join(&eng.bin_dir);
        let exe = d.join(&eng.binary);
        if !is_executable(&exe) {
            self.skip(&eng.id, format!("not installed ({})", exe.display()));
            log(&format!("skip {}: not installed", eng.id));
            return None;
        }
        let min_mem = doc
            .get("guards")
            .and_then(|g| g.as_table())
            .and_then(|g| num(g.get("min_mem_available_gib")))
            .unwrap_or(2.0);
        if let Some(ma) = mem_available_gib() {
            if ma < min_mem {
                self.skip(&eng.id, format!("MemAvailable {:.1} GiB below the guard", ma));
                return None;
            }
        }
        let mut ld = d.display().to_string();
        if let Ok(old) = std::env::var("LD_LIBRARY_PATH") {
            if !old.is_empty() {
                ld = format!("{}:{}", ld, old);
            }
        }
        log(&format!("start {}: {} {}", eng.id, eng.binary, cmd.args.join(" ")));
        let mut c = Command::new(&exe);
        c.args(&cmd.args).envs(&cmd.env).env("LD_LIBRARY_PATH", ld);
        signals::unblock_in_child(&mut c);
        let mut child = match c.spawn() {
            Ok(ch) => ch,
            Err(e) => {
                let err = format!("start: {}", e);
                log(&format!("fail {}: {}", eng.id, err));
                self.skip(&eng.id, err.clone());
                self.attempts.push(Attempt { engine: eng.id.clone(), outcome: format!("fail:{}", err), tg_tok_s: None, rss_mib: None });
                return None;
            }
        };
        self.shared.child_pid.store(child.id() as i32, Ordering::SeqCst);
        // a signal that came between the start and the store above still reaches the engine
        if let Some(sig) = self.shared.stopping() {
            signals::kill(child.id() as i32, sig);
        }
        let mut err = self.wait_health(&mut child);
        let mut tg = None;
        if err.is_none() {
            (err, tg) = Self::smoke(self.cfg.port);
        }
        if err.is_none() {
            if let Some(ma) = mem_available_gib() {
                if ma < min_mem {
                    err = Some(format!("guard: MemAvailable {:.1} GiB after load", ma));
                }
            }
        }
        let rss = peak_rss_mib(child.id());
        if let Some(err) = err {
            stop_child(&mut child, STOP_GRACE);
            self.shared.child_pid.store(0, Ordering::SeqCst);
            self.skip(&eng.id, err.clone());
            self.attempts.push(Attempt { engine: eng.id.clone(), outcome: format!("fail:{}", err), tg_tok_s: None, rss_mib: rss });
            log(&format!("fail {}: {}", eng.id, err));
            return None;
        }
        self.attempts.push(Attempt { engine: eng.id.clone(), outcome: "ok".into(), tg_tok_s: tg, rss_mib: rss });
        Some((child, eng))
    }

    /// Run the chain; the exit code (the engine's, 128 + signal, 2 bad recipe, 3 invalid, 4 nothing started).
    pub fn run(&mut self) -> i32 {
        let doc = match self.recipe() {
            Ok(d) => d,
            Err(e) => {
                log(&format!("recipe: {}", e));
                return 2;
            }
        };
        if num(recipe::version(&doc)) != Some(2.0) {
            log("not a format 2 recipe");
            return 2;
        }
        let errs = recipe::validate(&doc, &self.reg);
        if !errs.is_empty() {
            log(&format!("recipe invalid: {}", errs.join("; ")));
            return 3;
        }
        let n = doc.get("candidate").and_then(|c| c.as_array()).map(|a| a.len()).unwrap_or(0);
        for i in 0..n {
            if let Some(sig) = self.shared.stopping() {
                return 128 + sig;
            }
            let Some((mut child, eng)) = self.try_candidate(&doc, i) else {
                continue;
            };
            if let Err(e) = self.write_status(&eng, child.id()) {
                log(&format!("status file: {}", e));
            }
            let rc = match child.wait() {
                Ok(st) => returncode(st),
                Err(e) => {
                    log(&format!("wait: {}", e));
                    1
                }
            };
            self.shared.child_pid.store(0, Ordering::SeqCst);
            let _ = std::fs::remove_file(self.status_path());
            return if rc >= 0 { rc } else { 128 - rc };
        }
        if let Some(sig) = self.shared.stopping() {
            return 128 + sig;
        }
        log(&format!(
            "no candidate started: {}",
            self.skipped.iter().map(|s| format!("{}: {}", s.engine, s.why)).collect::<Vec<_>>().join("; ")
        ));
        4
    }
}

/// Mirrors the NpuHeap test of `llm/recipe/tests/test_power.py`.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npu_heap_ok_needs_a_rw_open() {
        assert!(!npu_heap_ok(Some(Path::new("/nonexistent/dma_heap"))));
        let p = std::env::temp_dir().join(format!("iceland-llm-heap-{}", std::process::id()));
        std::fs::write(&p, b"").unwrap();
        assert!(npu_heap_ok(Some(&p)));
        std::fs::remove_file(&p).unwrap();
    }
}
