//! Power profiles (design section 15): Everyday (default), Performance and Custom. Exact port of `power.py`.
//!
//! The owner's rule (15 Dec 2026): the app is designed around a cool, efficient everyday mode; peak speed is an
//! explicit choice. A profile turns into engine arguments and environment only. The app never writes clocks,
//! governors or thermal settings itself.
//!
//! Everyday
//!   - Measured on the tablet (E1-E3, 15 Dec, 10-min chat): everyday 27.0 tok/s, shell max 28 C, gear 0; the old
//!     spin-wait profile 26.7 tok/s, shell 33 C, gear 3. A balanced-class NPU mode together with DSP sleep stalls
//!     decode at ~2 tok/s, so [`check`] refuses that pair.
//!   - NPU host thread blocks instead of spin-waiting (`GGML_HEXAGON_OPPOLL=0`). The upstream default spins up
//!     to 50 ms. K1221 (21 Dec, Qwen3-4B Q4_0, llama.cpp 20dfac5 + iceland patch): spin 27.9 tok/s at 13 % CPU and
//!     NSP 95 C, block 27.3 tok/s at 3 % CPU and NSP 79 C. On the older engine (b344b48) a blocking wait gave
//!     2.0 tok/s (E1), so "block" needs the 21 Dec engine build or newer;
//!   - NPU power mode stays "burst" (the upstream default): with the CPU no longer spinning it is the fastest
//!     mode at a moderate temperature;
//!   - at most 4 CPU threads, and the CPU threadpool does not spin (llama.cpp `--poll 0`).
//!
//! Cool
//!   - for long sessions: block + "high_performance" (K1221: 24.1 tok/s, -12 %, NSP 68 C), no DSP sleep.
//!     "balanced" (20.1 tok/s, -27 %) stays available through Custom.
//!
//! Performance
//!   - "burst", up to 6 CPU threads (never 8: spinning threads on all cores cut memory bandwidth), CPU poll 50,
//!     FastRPC poll QoS 1000 us for the lowest NPU round trip; the NPU host thread naps (nap:50) as well, since the
//!     spin-wait gained <= 1.4 % prefill and 0 % decode (E4, 15 Dec).
//!
//! Custom
//!   - starts as a copy of a profile (key "base") and overrides any knob in [`KNOBS`].

use std::collections::BTreeMap;
use std::fmt;

use toml::{Table, Value};

use crate::pyish::{digits_in, py_repr, py_repr_str};
use crate::registry::Engine;

pub const NPU_POWER_MODES: [&str; 8] = [
    "low_power_saver",
    "power_saver",
    "high_power_saver",
    "low_balanced",
    "balanced",
    "high_performance",
    "sustained_high_performance",
    "burst",
];
pub const RPC_QOS: [&str; 4] = ["off", "pm", "adaptive", "poll"];
pub const PROFILES: [&str; 3] = ["everyday", "cool", "performance"];
pub const DEFAULT: &str = "everyday";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnobType {
    Int,
    Str,
    Bool,
}

impl KnobType {
    pub fn name(self) -> &'static str {
        match self {
            KnobType::Int => "int",
            KnobType::Str => "str",
            KnobType::Bool => "bool",
        }
    }

    fn matches(self, v: &Value) -> bool {
        matches!(
            (self, v),
            (KnobType::Int, Value::Integer(_)) | (KnobType::Str, Value::String(_)) | (KnobType::Bool, Value::Boolean(_))
        )
    }
}

/// knob -> type, in `power.KNOBS` order.
pub const KNOBS: [(&str, KnobType); 6] = [
    ("threads_max", KnobType::Int), // CPU compute threads cap (1..6)
    ("cpu_poll", KnobType::Int),    // llama.cpp --poll 0..100 (0 = threads sleep)
    ("npu_wait", KnobType::Str),    // "block" | "spin" | "hybrid:<ms>" | "nap:<us>"
    ("npu_power", KnobType::Str),   // one of NPU_POWER_MODES
    ("npu_sleep", KnobType::Bool),  // allow the DSP to sleep between batches (iceland ggml-hexagon patch)
    ("rpc_qos", KnobType::Str),     // "off" | "pm" | "adaptive" | "poll:<us>"
];

/// A checked knob set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Knobs {
    pub threads_max: i64,
    pub cpu_poll: i64,
    pub npu_wait: String,
    pub npu_power: String,
    pub npu_sleep: bool,
    pub rpc_qos: String,
}

impl Knobs {
    pub fn to_table(&self) -> Table {
        let mut t = Table::new();
        t.insert("threads_max".into(), Value::Integer(self.threads_max));
        t.insert("cpu_poll".into(), Value::Integer(self.cpu_poll));
        t.insert("npu_wait".into(), Value::String(self.npu_wait.clone()));
        t.insert("npu_power".into(), Value::String(self.npu_power.clone()));
        t.insert("npu_sleep".into(), Value::Boolean(self.npu_sleep));
        t.insert("rpc_qos".into(), Value::String(self.rpc_qos.clone()));
        t
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "threads_max": self.threads_max, "cpu_poll": self.cpu_poll, "npu_wait": self.npu_wait,
            "npu_power": self.npu_power, "npu_sleep": self.npu_sleep, "rpc_qos": self.rpc_qos,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PowerError(pub String);

impl fmt::Display for PowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PowerError {}

fn err<T>(m: impl Into<String>) -> Result<T, PowerError> {
    Err(PowerError(m.into()))
}

/// `PROFILES[name]`.
pub fn profile(name: &str) -> Option<Knobs> {
    match name {
        "everyday" => Some(Knobs {
            threads_max: 4,
            cpu_poll: 0,
            npu_wait: "block".into(),
            npu_power: "burst".into(),
            npu_sleep: false,
            rpc_qos: "pm".into(),
        }),
        // long sessions (K1221, 21 Dec: 24.1 tok/s and NSP 68 C, against burst 27.3 tok/s and 79 C)
        "cool" => Some(Knobs {
            threads_max: 4,
            cpu_poll: 0,
            npu_wait: "block".into(),
            npu_power: "high_performance".into(),
            npu_sleep: false,
            rpc_qos: "pm".into(),
        }),
        // performance: E4 (15 Dec) showed the NPU spin-wait gains <= 1.4 % prefill and 0 % decode, so it naps
        // too; cpu_poll 50 stays for the CPU-only engine (24.1 vs 22.7 tok/s)
        "performance" => Some(Knobs {
            threads_max: 6,
            cpu_poll: 50,
            npu_wait: "nap:50".into(),
            npu_power: "burst".into(),
            npu_sleep: false,
            rpc_qos: "poll:1000".into(),
        }),
        _ => None,
    }
}

/// The knob set for a profile name, or for "custom" with overrides (`custom["base"]` picks the start).
pub fn resolve(profile_name: Option<&str>, custom: Option<&Table>) -> Result<Knobs, PowerError> {
    let given = profile_name.filter(|s| !s.is_empty());
    let name = given.unwrap_or(DEFAULT).to_lowercase();
    let k = if name == "custom" {
        let mut custom = custom.cloned().unwrap_or_default();
        let base = custom.remove("base").unwrap_or_else(|| Value::String(DEFAULT.into()));
        let Some(start) = base.as_str().and_then(profile) else {
            return err(format!("custom base {} is not a profile", py_repr(Some(&base))));
        };
        let mut k = start.to_table();
        for (key, val) in custom {
            if !KNOBS.iter().any(|(n, _)| *n == key) {
                return err(format!("unknown power knob {}", py_repr_str(&key)));
            }
            k.insert(key, val);
        }
        k
    } else if let Some(p) = profile(&name) {
        p.to_table()
    } else {
        return err(format!("unknown power profile {}", py_repr_str(given.unwrap_or(DEFAULT))));
    };
    check(&k)
}

/// `power.check`: types and limits; returns the typed knobs.
pub fn check(k: &Table) -> Result<Knobs, PowerError> {
    for (key, typ) in KNOBS {
        match k.get(key) {
            Some(v) if typ.matches(v) => {}
            _ => return err(format!("power knob {} must be {}", key, typ.name())),
        }
    }
    let int = |key: &str| k[key].as_integer().expect("checked");
    let st = |key: &str| k[key].as_str().expect("checked").to_owned();
    let knobs = Knobs {
        threads_max: int("threads_max"),
        cpu_poll: int("cpu_poll"),
        npu_wait: st("npu_wait"),
        npu_power: st("npu_power"),
        npu_sleep: k["npu_sleep"].as_bool().expect("checked"),
        rpc_qos: st("rpc_qos"),
    };
    if !(1..=6).contains(&knobs.threads_max) {
        return err("threads_max must be 1..6 (8 spinning threads cut memory bandwidth)");
    }
    if !(0..=100).contains(&knobs.cpu_poll) {
        return err("cpu_poll must be 0..100");
    }
    if !NPU_POWER_MODES.contains(&knobs.npu_power.as_str()) {
        return err(format!("npu_power must be one of {}", NPU_POWER_MODES.join(", ")));
    }
    let w = knobs.npu_wait.as_str();
    let ok = matches!(w, "block" | "spin")
        || (w.starts_with("hybrid:") && digits_in(&w[7..], 1, 1000))
        || (w.starts_with("nap:") && digits_in(&w[4..], 10, 5000));
    if !ok {
        return err("npu_wait must be block, spin, hybrid:<1..1000 ms> or nap:<10..5000 us>");
    }
    // DSP sleep only takes effect up to "balanced" (htp/main.c patch) and there it stalls decode: refuse it
    let idx = |m: &str| NPU_POWER_MODES.iter().position(|x| *x == m).expect("checked above");
    if knobs.npu_sleep && idx(&knobs.npu_power) <= idx("balanced") {
        return err("npu_sleep with a balanced or saver NPU power mode stalls decode (~2 tok/s); turn npu_sleep off (above balanced it has no effect)");
    }
    let q = knobs.rpc_qos.as_str();
    if !matches!(q, "off" | "pm" | "adaptive") && !(q.starts_with("poll:") && digits_in(&q[5..], 100, 5000)) {
        return err("rpc_qos must be off, pm, adaptive or poll:<100..5000 us> (10000 is rejected by FastRPC)");
    }
    Ok(knobs)
}

fn oppoll(w: &str) -> String {
    match w {
        "block" => "0".into(),
        "spin" => "1".into(),
        _ if w.starts_with("nap:") => "1".into(),
        _ => w[7..].into(),
    }
}

/// `GGML_HEXAGON_OPPOLL_NAP_US`: the nap length for "nap:<us>", else "0".
fn nap_us(w: &str) -> String {
    w.strip_prefix("nap:").unwrap_or("0").into()
}

/// What a profile adds to one engine start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Applied {
    pub threads: i64,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
}

/// `power.apply`: (threads, extra_args, env) for engine `eng` under the knob set.
pub fn apply(eng: &Engine, threads: i64, knobs: &Knobs) -> Applied {
    let threads = threads.min(knobs.threads_max).max(1);
    let mut args = Vec::new();
    let mut env = BTreeMap::new();
    if eng.binary == "llama-server" {
        args.push("--poll".into());
        args.push(knobs.cpu_poll.to_string());
    }
    if eng.uses_npu() {
        env.insert("GGML_HEXAGON_OPPOLL".into(), oppoll(&knobs.npu_wait));
        env.insert("GGML_HEXAGON_OPPOLL_NAP_US".into(), nap_us(&knobs.npu_wait));
        env.insert("GGML_HEXAGON_POWER_MODE".into(), knobs.npu_power.clone());
        env.insert("GGML_HEXAGON_HTP_SLEEP".into(), if knobs.npu_sleep { "1" } else { "0" }.into());
        env.insert("GGML_HEXAGON_RPC_QOS".into(), knobs.rpc_qos.clone());
    }
    Applied { threads, args, env }
}

/// Mirrors `llm/recipe/tests/test_power.py`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe;
    use crate::registry::Registry;

    fn eng() -> Registry {
        Registry::embedded().unwrap()
    }

    fn table(pairs: &[(&str, Value)]) -> Table {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    #[test]
    fn test_everyday_is_default_and_cool() {
        let e = eng();
        let k = resolve(None, None).unwrap();
        assert_eq!(k, profile("everyday").unwrap());
        let a = apply(e.get("llama-htp").unwrap(), 6, &k);
        assert_eq!(a.threads, 4);
        assert_eq!(a.args, vec!["--poll", "0"]);
        assert_eq!(a.env["GGML_HEXAGON_OPPOLL"], "0");
        assert_eq!(a.env["GGML_HEXAGON_OPPOLL_NAP_US"], "0");
        assert_eq!(a.env["GGML_HEXAGON_POWER_MODE"], "burst");
        assert_eq!(a.env["GGML_HEXAGON_HTP_SLEEP"], "0");
    }

    #[test]
    fn test_cool_blocks_at_high_performance() {
        let e = eng();
        let a = apply(e.get("llama-htp").unwrap(), 6, &resolve(Some("cool"), None).unwrap());
        assert_eq!((a.threads, a.args.clone()), (4, vec!["--poll".to_string(), "0".to_string()]));
        assert_eq!(a.env["GGML_HEXAGON_OPPOLL"], "0");
        assert_eq!(a.env["GGML_HEXAGON_POWER_MODE"], "high_performance");
    }

    #[test]
    fn test_performance_naps_on_the_npu() {
        let e = eng();
        let a = apply(e.get("llama-htp").unwrap(), 8, &resolve(Some("performance"), None).unwrap());
        assert_eq!(a.threads, 6);
        assert_eq!(a.args, vec!["--poll", "50"]);
        assert_eq!(a.env["GGML_HEXAGON_OPPOLL"], "1");
        assert_eq!(a.env["GGML_HEXAGON_OPPOLL_NAP_US"], "50");
        assert_eq!(a.env["GGML_HEXAGON_POWER_MODE"], "burst");
        assert_eq!(a.env["GGML_HEXAGON_RPC_QOS"], "poll:1000");
    }

    #[test]
    fn test_cpu_engine_gets_no_npu_env() {
        let e = eng();
        let a = apply(e.get("llama-cpu").unwrap(), 6, &resolve(None, None).unwrap());
        assert_eq!((a.threads, a.args, a.env.len()), (4, vec!["--poll".to_string(), "0".to_string()], 0));
    }

    #[test]
    fn test_bmoe_gets_threads_only() {
        let e = eng();
        let a = apply(e.get("bmoe-cpu").unwrap(), 6, &resolve(None, None).unwrap());
        assert_eq!((a.threads, a.args.len(), a.env.len()), (4, 0, 0));
    }

    #[test]
    fn test_custom_overrides_and_checks() {
        let c = table(&[
            ("base", Value::String("performance".into())),
            ("threads_max", Value::Integer(3)),
            ("npu_power", Value::String("sustained_high_performance".into())),
        ]);
        let k = resolve(Some("custom"), Some(&c)).unwrap();
        assert_eq!((k.threads_max, k.npu_wait.as_str()), (3, "nap:50"));
        for bad in [
            table(&[("threads_max", Value::Integer(8))]),
            table(&[("rpc_qos", Value::String("poll:10000".into()))]),
            table(&[("warp", Value::Integer(1))]),
            table(&[("npu_wait", Value::String("hybrid:0".into()))]),
            table(&[("npu_wait", Value::String("nap:5".into()))]),
        ] {
            assert!(resolve(Some("custom"), Some(&bad)).is_err(), "{:?}", bad);
        }
        assert!(resolve(Some("turbo"), None).is_err());
        // balanced-class NPU mode + DSP sleep stalls decode (E1/E2b): refused; burst + sleep is allowed (no effect)
        let sleep_on = |base: &str| {
            table(&[("base", Value::String(base.into())), ("npu_sleep", Value::Boolean(true))])
        };
        let balanced_sleep = table(&[
            ("base", Value::String("cool".into())),
            ("npu_power", Value::String("balanced".into())),
            ("npu_sleep", Value::Boolean(true)),
        ]);
        assert!(resolve(Some("custom"), Some(&balanced_sleep)).is_err());
        assert!(resolve(Some("custom"), Some(&sleep_on("cool"))).unwrap().npu_sleep);
        assert!(resolve(Some("custom"), Some(&sleep_on("everyday"))).unwrap().npu_sleep);
        assert_eq!(resolve(Some("cool"), None).unwrap().npu_power, "high_performance");
    }

    #[test]
    fn test_candidate_args_carry_the_profile() {
        let e = eng();
        let doc: Table = toml::from_str(
            "[model]\npaths = [\"/nonexistent/m.gguf\"]\n\
             [[candidate]]\nengine = \"llama-cpu\"\nsettings = { ctx = 4096, threads = 6, kv = \"f16\" }\n",
        )
        .unwrap();
        let at = |a: &Vec<String>, f: &str| a[a.iter().position(|x| x == f).unwrap() + 1].clone();
        let c = recipe::candidate_args(&doc, 0, 8765, &e, None, None).unwrap();
        assert_eq!(at(&c.args, "--threads"), "4");
        assert_eq!(at(&c.args, "--poll"), "0");
        let c = recipe::candidate_args(&doc, 0, 8765, &e, Some("performance"), None).unwrap();
        assert_eq!(at(&c.args, "--threads"), "6");
        assert_eq!(at(&c.args, "--poll"), "50");
    }
}
