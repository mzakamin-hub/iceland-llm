//! `iceland-llm`: the launcher + API front (phase 1, no UI).
//!
//! ```text
//! iceland-llm serve NAME [options]     launcher + API front: engine on --engine-port, API on 127.0.0.1:8765
//! iceland-llm launch NAME [options]    launcher only (drop-in for the Python iceland-llm-launch; engine on --port)
//! iceland-llm proxy --upstream-port N  API front only, for an engine started elsewhere
//! iceland-llm args RECIPE [--candidate I] [--port N] [--power P] [--power-custom FILE]
//! iceland-llm check RECIPE             validate a recipe (exit 1 with the problems)
//! iceland-llm power [PROFILE] [--power-custom FILE]
//! ```

mod auth;
mod proxy;

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::exit;
use std::sync::Arc;

use iceland_llm_core::launcher::{self, Launcher, Shared};
use iceland_llm_core::registry::Registry;
use iceland_llm_core::{power, recipe, signals};

use auth::ApiKey;

const USAGE: &str = "usage: iceland-llm <serve|launch|proxy|args|check|power> ...

  serve NAME     run recipe NAME (~/.config/iceland-llm/recipes/NAME.toml) with fallback, behind the API front
  launch NAME    run recipe NAME with fallback, engine directly on --port (like iceland-llm-launch)
  proxy          API front only (--upstream-port N)
  args RECIPE    print the engine command line of a candidate as JSON
  check RECIPE   validate a recipe file
  power [NAME]   print a power profile's knobs (everyday, cool, performance, custom)

options (serve / launch):
  --lib DIR --conf DIR --profile FILE --runtime-dir DIR --registry FILE
  --power everyday|cool|performance|custom   (ICELAND_LLM_POWER; default everyday)
  --power-custom FILE                   JSON or TOML knobs (and base) for custom
  --port N (launch; ENGINE_PORT, default 8765)   --engine-port N (serve; default 8766)
API front (serve / proxy):
  --api-port N (default 8765)  --api-key-file FILE (or ICELAND_LLM_API_KEY_FILE / ICELAND_LLM_API_KEY)
  --reachable ADDR (repeatable; needs a key; Tailscale address, LAN only with --allow-lan)
  --rate-limit N (requests per minute per remote client, default 60; 0 = off)";

struct Opts {
    pos: Vec<String>,
    kv: HashMap<String, Vec<String>>,
    flags: Vec<String>,
}

impl Opts {
    fn parse(args: &[String], bools: &[&str]) -> Result<Opts, String> {
        let mut o = Opts { pos: Vec::new(), kv: HashMap::new(), flags: Vec::new() };
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if let Some(name) = a.strip_prefix("--") {
                if bools.contains(&name) {
                    o.flags.push(name.to_owned());
                } else if let Some((k, v)) = name.split_once('=') {
                    o.kv.entry(k.to_owned()).or_default().push(v.to_owned());
                } else {
                    let v = it.next().ok_or_else(|| format!("--{} needs a value", name))?;
                    o.kv.entry(name.to_owned()).or_default().push(v.clone());
                }
            } else {
                o.pos.push(a.clone());
            }
        }
        Ok(o)
    }

    fn get(&self, k: &str) -> Option<&str> {
        self.kv.get(k).and_then(|v| v.last()).map(String::as_str)
    }

    fn all(&self, k: &str) -> Vec<String> {
        self.kv.get(k).cloned().unwrap_or_default()
    }

    fn flag(&self, k: &str) -> bool {
        self.flags.iter().any(|f| f == k)
    }

    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T, String> {
        match self.get(k) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("--{}: not a number: {}", k, v)),
        }
    }
}

fn die(msg: &str) -> ! {
    eprintln!("iceland-llm: {}", msg);
    exit(2)
}

fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/".into()))
}

fn env_or(var: &str, default: PathBuf) -> PathBuf {
    std::env::var(var).ok().filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or(default)
}

fn registry(o: &Opts) -> Registry {
    let r = match o.get("registry") {
        Some(p) => Registry::load(Path::new(p)),
        None => Registry::embedded(),
    };
    r.unwrap_or_else(|e| die(&e.0))
}

/// Custom knobs from a JSON or TOML file.
fn power_custom(o: &Opts) -> Option<toml::Table> {
    let p = o.get("power-custom")?;
    let text = std::fs::read_to_string(p).unwrap_or_else(|e| die(&format!("{}: {}", p, e)));
    let t: Result<toml::Table, String> = if p.ends_with(".toml") {
        toml::from_str(&text).map_err(|e| e.to_string())
    } else {
        serde_json::from_str(&text).map_err(|e| e.to_string())
    };
    Some(t.unwrap_or_else(|e| die(&format!("{}: {}", p, e))))
}

fn power_name(o: &Opts) -> String {
    o.get("power").map(str::to_owned).or_else(|| std::env::var("ICELAND_LLM_POWER").ok()).unwrap_or_else(|| "everyday".into())
}

fn launcher_config(o: &Opts, name: &str, port: u16) -> launcher::Config {
    if !launcher::name_ok(name) {
        die("bad recipe name");
    }
    let h = home();
    let power = power_name(o);
    let custom = power_custom(o);
    // check the profile before anything starts
    if let Err(e) = power::resolve(Some(&power), custom.as_ref()) {
        die(&e.0);
    }
    launcher::Config {
        name: name.to_owned(),
        lib: o.get("lib").map(PathBuf::from).unwrap_or_else(|| env_or("ICELAND_LLM_LIB", h.join(".local/lib/iceland-llm"))),
        conf: o.get("conf").map(PathBuf::from).unwrap_or_else(|| env_or("ICELAND_LLM_CONF", h.join(".config/iceland-llm"))),
        profile_path: Some(o.get("profile").map(PathBuf::from).unwrap_or_else(|| h.join(".cache/iceland-llm/profile.json"))),
        port,
        runtime_dir: o.get("runtime-dir").map(PathBuf::from).unwrap_or_else(|| env_or("XDG_RUNTIME_DIR", PathBuf::from("/tmp"))),
        power_profile: Some(power),
        power_custom: custom,
        health_timeout: launcher::health_timeout_from_env(),
        status_extra: Default::default(),
    }
}

/// Bind the API front: loopback always; `--reachable` addresses only with a key and only Tailscale / LAN.
fn bind_front(o: &Opts, upstream_port: u16) -> (Arc<proxy::Proxy>, Vec<String>) {
    let key = ApiKey::from_sources(o.get("api-key-file")).unwrap_or_else(|e| die(&e));
    let api_port: u16 = o.num("api-port", 8765).unwrap_or_else(|e| die(&e));
    let rate: u32 = o.num("rate-limit", 60).unwrap_or_else(|e| die(&e));
    let mut addrs: Vec<SocketAddr> = vec![SocketAddr::from(([127, 0, 0, 1], api_port))];
    let reach = o.all("reachable");
    if !reach.is_empty() && key.is_none() {
        die("--reachable needs an API key (--api-key-file or ICELAND_LLM_API_KEY_FILE)");
    }
    for r in reach {
        let ip: IpAddr = r.parse().unwrap_or_else(|_| die(&format!("--reachable {}: not an IP address", r)));
        auth::check_reachable(ip, o.flag("allow-lan")).unwrap_or_else(|e| die(&e));
        addrs.push(SocketAddr::new(ip, api_port));
    }
    let p = proxy::Proxy::new(proxy::Config { upstream_port, key: key.clone(), rate_per_min: rate, ..Default::default() });
    let mut shown = Vec::new();
    for a in addrs {
        let l = TcpListener::bind(a).unwrap_or_else(|e| die(&format!("listen {}: {}", a, e)));
        p.spawn_listener(l).unwrap_or_else(|e| die(&format!("thread: {}", e)));
        shown.push(a.to_string());
    }
    eprintln!(
        "iceland-llm: API on {} -> engine 127.0.0.1:{} ({})",
        shown.join(", "),
        upstream_port,
        if key.is_some() { "API key required" } else { "no key: this device only" }
    );
    (p, shown)
}

fn run_launcher(cfg: launcher::Config, reg: Registry) -> ! {
    let shared = Arc::new(Shared::default());
    let sh = shared.clone();
    signals::spawn_waiter(move |sig| sh.on_signal(sig)).unwrap_or_else(|e| die(&format!("signal thread: {}", e)));
    let mut l = Launcher::new(cfg, reg, shared);
    exit(l.run())
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = argv.first().cloned() else {
        eprintln!("{}", USAGE);
        exit(2)
    };
    let o = Opts::parse(&argv[1..], &["allow-lan", "help"]).unwrap_or_else(|e| die(&e));
    if o.flag("help") || cmd == "help" || cmd == "--help" || cmd == "-h" {
        println!("{}", USAGE);
        return;
    }
    match cmd.as_str() {
        "serve" => {
            // block SIGTERM / SIGINT / SIGHUP before any thread starts; the signal thread forwards them
            signals::block();
            let name = o.pos.first().cloned().unwrap_or_else(|| die("serve: recipe NAME missing"));
            let engine_port: u16 = o.num("engine-port", 8766).unwrap_or_else(|e| die(&e));
            let mut cfg = launcher_config(&o, &name, engine_port);
            let reg = registry(&o);
            let (_proxy, shown) = bind_front(&o, engine_port);
            cfg.status_extra.insert("api".into(), serde_json::json!(shown));
            run_launcher(cfg, reg)
        }
        "launch" => {
            signals::block();
            let name = o.pos.first().cloned().unwrap_or_else(|| die("launch: recipe NAME missing"));
            let dflt = std::env::var("ENGINE_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(8765);
            let port: u16 = o.num("port", dflt).unwrap_or_else(|e| die(&e));
            let cfg = launcher_config(&o, &name, port);
            run_launcher(cfg, registry(&o))
        }
        "proxy" => {
            let up: u16 = o.get("upstream-port").unwrap_or_else(|| die("proxy: --upstream-port missing"))
                .parse().unwrap_or_else(|_| die("--upstream-port: not a number"));
            let _p = bind_front(&o, up);
            // the listener threads do the work; the main thread sleeps until the process is signalled
            loop {
                std::thread::park();
            }
        }
        "args" => {
            let path = o.pos.first().unwrap_or_else(|| die("args: RECIPE missing"));
            let doc = recipe::load_path(Path::new(path)).unwrap_or_else(|e| die(&e.0));
            let i: usize = o.num("candidate", 0).unwrap_or_else(|e| die(&e));
            let port: u16 = o.num("port", 8766).unwrap_or_else(|e| die(&e));
            let reg = registry(&o);
            match recipe::candidate_args(&doc, i, port, &reg, Some(&power_name(&o)), power_custom(&o).as_ref()) {
                Ok(c) => println!("{}", serde_json::to_string_pretty(&c.to_json()).unwrap_or_default()),
                Err(e) => {
                    eprintln!("iceland-llm: {}", e);
                    exit(1)
                }
            }
        }
        "check" => {
            let path = o.pos.first().unwrap_or_else(|| die("check: RECIPE missing"));
            let doc = recipe::load_path(Path::new(path)).unwrap_or_else(|e| die(&e.0));
            let errs = recipe::validate(&doc, &registry(&o));
            for e in &errs {
                println!("{}", e);
            }
            exit(if errs.is_empty() { 0 } else { 1 })
        }
        "power" => {
            let name = o.pos.first().cloned().unwrap_or_else(|| power_name(&o));
            match power::resolve(Some(&name), power_custom(&o).as_ref()) {
                Ok(k) => println!("{}", serde_json::to_string_pretty(&k.to_json()).unwrap_or_default()),
                Err(e) => {
                    eprintln!("iceland-llm: {}", e);
                    exit(1)
                }
            }
        }
        _ => {
            eprintln!("{}", USAGE);
            exit(2)
        }
    }
}
