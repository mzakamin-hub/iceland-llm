//! Recipe format 2 (`recipe2.py`): a ranked list of engine candidates, each with its requirements and
//! settings, plus a `[measured]` block written only by our runs.
//!
//! ```text
//! [recipe] [model] [[candidate]]... [guards] [measured]
//! ```
//!
//! Recipes are TOML as `recipe2.dumps` writes them (JSON with the same structure is read too). Documents stay
//! loosely typed ([`toml::Table`]) because [`validate`] has to report wrong types with the reference's messages.
//! Format 1 recipes are not run by this port (the Python launcher refuses them as well).

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use toml::{Table, Value};

use crate::power::{self, PowerError};
use crate::pyish::{as_str, num, py_float, py_repr, py_str, truthy, type_name};
use crate::registry::Registry;

pub const FORMAT: i64 = 2;

/// Settings keys each candidate may carry (anything else is refused), with their Python types.
pub const SETTING_KEYS: &[(&str, &str)] = &[
    ("ctx", "int"),
    ("kv", "str"),
    ("spec", "str"),
    ("threads", "int"),
    ("io_threads", "int"),
    ("cache_mb", "int"),
    ("stream", "str"),
    ("device_cache_mb", "int"),
    ("devices", "str"),
    ("load_mode", "str"),
    ("gpu_layers", "str"),
    ("cpu_moe", "bool"),
    ("moe_cache_mib", "int"),
    ("device", "str"),
    ("expert_cache_mb", "int"),
    ("draft", "int"),
    ("experts", "str"),
    ("tables", "str"),
    ("row_stream", "bool"),
    ("row_stream_mb", "int"),
];
pub const KV_TYPES: [&str; 3] = ["f16", "q8_0", "q4_0"];
pub const LOAD_MODES: [&str; 4] = ["mmap", "mlock", "dio", "none"];
pub const SPECS: [&str; 6] = ["none", "mtp", "ngram", "lookup", "dflash2", "drafter"];
pub const LOSSY_STREAMS: [&str; 2] = ["split-2+2", "hot-bias"];
/// `compat.USES` keys.
pub const USES: [&str; 5] = ["coding", "chat", "vision", "small", "long"];
/// `compat.QUALITY_ORDER`.
pub const QUALITY_ORDER: [&str; 4] = ["lossless", "near", "unchecked", "lossy"];

/// `plan.MODES`: stream mode -> bmoe-server flags (`None`: needs our BMoE patches or a stage gate).
/// The outer `None` means the mode is unknown.
pub fn stream_mode_flags(mode: &str) -> Option<Option<&'static [&'static str]>> {
    Some(match mode {
        "resident" => Some(&["--load-all"][..]),
        "mmap" => Some(&[][..]),
        "odirect-lru" => Some(&["--moe-stream", "--overlap"][..]),
        "pread-slab" => None,
        "prefetch" => Some(&["--moe-stream", "--overlap", "--predict-prefetch"][..]),
        "lazy-rows" => Some(&["--moe-stream", "--overlap", "--row-stream"][..]),
        "split-2+2" => None,
        "hot-bias" => Some(&["--moe-stream", "--overlap", "--expert-substitute", "0.1"][..]),
        "dsp-fused" => None,
        "gpu-cache" => None,
        _ => return None,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecipeError(pub String);

impl fmt::Display for RecipeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RecipeError {}

impl From<PowerError> for RecipeError {
    fn from(e: PowerError) -> Self {
        RecipeError(e.0)
    }
}

fn rerr<T>(m: impl Into<String>) -> Result<T, RecipeError> {
    Err(RecipeError(m.into()))
}

/// Read a TOML recipe (`recipe2.loads`).
pub fn loads(text: &str) -> Result<Table, RecipeError> {
    toml::from_str(text).map_err(|e| RecipeError(format!("recipe: {}", e)))
}

/// Read a JSON recipe with the same structure (null values are not allowed).
pub fn loads_json(text: &str) -> Result<Table, RecipeError> {
    serde_json::from_str(text).map_err(|e| RecipeError(format!("recipe (JSON): {}", e)))
}

/// Read a recipe file: `.json` as JSON, everything else as TOML.
pub fn load_path(path: &Path) -> Result<Table, RecipeError> {
    let text = std::fs::read_to_string(path).map_err(|e| RecipeError(format!("{}: {}", path.display(), e)))?;
    if path.extension().and_then(|e| e.to_str()) == Some("json") {
        loads_json(&text)
    } else {
        loads(&text)
    }
}

/// `recipe.format`.
pub fn version(doc: &Table) -> Option<&Value> {
    doc.get("recipe").and_then(|r| r.get("format"))
}

fn table<'a>(doc: &'a Table, key: &str, empty: &'a Table) -> &'a Table {
    doc.get(key).and_then(Value::as_table).unwrap_or(empty)
}

fn meets_floor(cls: &str, floor: &str) -> bool {
    let i = |s: &str| QUALITY_ORDER.iter().position(|q| *q == s);
    matches!((i(cls), i(floor)), (Some(a), Some(b)) if a <= b)
}

/// `recipe2.validate`: the list of problems (empty when the recipe can run).
pub fn validate(doc: &Table, reg: &Registry) -> Vec<String> {
    let mut errs = Vec::new();
    for sec in ["recipe", "model", "candidate", "guards"] {
        if !doc.contains_key(sec) {
            errs.push(format!("missing [{}]", sec));
        }
    }
    if !errs.is_empty() {
        return errs;
    }
    let empty = Table::new();
    let rec = table(doc, "recipe", &empty);
    let model = table(doc, "model", &empty);
    if num(rec.get("format")) != Some(FORMAT as f64) {
        errs.push("recipe.format must be 2".into());
    }
    if !matches!(rec.get("name"), Some(Value::String(s)) if !s.is_empty()) {
        errs.push("recipe.name missing".into());
    }
    if !as_str(rec.get("use")).map(|u| USES.contains(&u)).unwrap_or(false) {
        errs.push(format!("recipe.use {} unknown", py_repr(rec.get("use"))));
    }
    let near = Value::String("near".into());
    let floor_v = rec.get("quality_floor").unwrap_or(&near);
    let floor = floor_v.as_str();
    if !floor.map(|f| QUALITY_ORDER.contains(&f) && f != "lossy").unwrap_or(false) {
        errs.push(format!("recipe.quality_floor {} not allowed as a default", py_repr(Some(floor_v))));
    }
    if let (Some(q), Some(f)) = (as_str(model.get("quality")), floor) {
        if QUALITY_ORDER.contains(&q) && QUALITY_ORDER.contains(&f) && !meets_floor(q, f)
            && !truthy(rec.get("allow_below_floor"))
        {
            errs.push(format!("model quality {} is below the floor {}", q, f));
        }
    }
    let cands = match doc.get("candidate") {
        Some(Value::Array(a)) if !a.is_empty() => a,
        _ => {
            errs.push("no [[candidate]]".into());
            return errs;
        }
    };
    let use_ = as_str(rec.get("use"));
    for (i, cv) in cands.iter().enumerate() {
        let w = format!("candidate {}", i + 1);
        let c = cv.as_table().unwrap_or(&empty);
        let Some(eng) = as_str(c.get("engine")).and_then(|id| reg.get(id)) else {
            errs.push(format!("{}: engine {} not in the registry", w, py_repr(c.get("engine"))));
            continue;
        };
        let req_ok = if truthy(c.get("requires")) {
            match c.get("requires") {
                Some(Value::Array(a)) => {
                    a.len() == eng.requires.len()
                        && a.iter().zip(&eng.requires).all(|(x, r)| x.as_str() == Some(r.as_str()))
                }
                _ => false,
            }
        } else {
            eng.requires.is_empty()
        };
        if !req_ok {
            errs.push(format!("{}: requires differ from the registry", w));
        }
        let Some(s) = c.get("settings").and_then(Value::as_table) else {
            errs.push(format!("{}: settings missing", w));
            continue;
        };
        let n0 = errs.len();
        for (k, v) in s {
            match SETTING_KEYS.iter().find(|(n, _)| n == k) {
                None => errs.push(format!("{}: setting {} unknown", w, k)),
                Some((_, t)) if type_name(v) != *t => {
                    errs.push(format!("{}: setting {} has type {}", w, k, type_name(v)))
                }
                _ => {}
            }
        }
        if errs.len() > n0 {
            continue;
        }
        let ctx = num(s.get("ctx")).unwrap_or(0.0);
        if !(256.0 <= ctx && ctx <= eng.max_ctx as f64) {
            errs.push(format!("{}: ctx outside 256..{}", w, eng.max_ctx));
        }
        let kv = as_str(s.get("kv")).unwrap_or("f16");
        if !KV_TYPES.contains(&kv) {
            errs.push(format!("{}: kv {} unknown", w, py_repr(s.get("kv"))));
        }
        if floor == Some("lossless") && kv != "f16" {
            errs.push(format!("{}: lossless floor needs kv f16", w));
        }
        if as_str(s.get("kv")) == Some("q4_0")
            && (floor == Some("lossless") || (floor == Some("near") && use_ != Some("long")))
        {
            errs.push(format!("{}: kv q4_0 is below the {} floor", w, py_str(floor_v)));
        }
        if !matches!(as_str(s.get("tables")), None | Some("flash") | Some("ram")) {
            errs.push(format!("{}: tables {} unknown (flash / ram)", w, py_repr(s.get("tables"))));
        }
        let sp = as_str(s.get("spec")).unwrap_or("none");
        if !SPECS.contains(&sp) || (sp != "none" && !eng.spec.iter().any(|x| x == sp)) {
            errs.push(format!("{}: spec {} not supported by {}", w, py_repr(s.get("spec")), eng.id));
        }
        if truthy(s.get("stream")) && as_str(s.get("stream")).and_then(stream_mode_flags).is_none() {
            errs.push(format!("{}: stream {} unknown", w, py_repr(s.get("stream"))));
        }
        if let Some(st) = as_str(s.get("stream")).filter(|x| LOSSY_STREAMS.contains(x)) {
            errs.push(format!("{}: lossy stream {} is never a recipe default", w, st));
        }
        if truthy(s.get("load_mode")) && !as_str(s.get("load_mode")).map(|m| LOAD_MODES.contains(&m)).unwrap_or(false)
        {
            errs.push(format!("{}: load_mode {} unknown", w, py_repr(s.get("load_mode"))));
        }
        let cache = num(s.get("cache_mb")).unwrap_or(0.0);
        if eng.id.starts_with("bmoe") && 0.0 < cache && cache < 1500.0 {
            errs.push(format!("{}: bmoe-server refuses a cache under 1500 MiB", w));
        }
        if let Some(e) = c.get("estimate_tok_s") {
            if !matches!(e, Value::Array(a) if a.len() == 2) {
                errs.push(format!("{}: estimate_tok_s must be [low, high]", w));
            }
        }
    }
    let g = table(doc, "guards", &empty);
    if num(g.get("max_swap_mib")).unwrap_or(0.0) != 0.0 {
        errs.push("guards.max_swap_mib must be 0".into());
    }
    if num(g.get("skin_c_max")).unwrap_or(42.0) > 45.0 {
        errs.push("guards.skin_c_max above 45 C".into());
    }
    if num(g.get("min_mem_available_gib")).unwrap_or(2.0) < 1.0 {
        errs.push("guards.min_mem_available_gib below 1 GiB".into());
    }
    errs
}

/// One engine start: the registry id, the arguments after the binary, and the environment to add.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateCmd {
    pub engine: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
}

impl CandidateCmd {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({"engine": self.engine, "args": self.args, "env": self.env})
    }
}

/// `int(v)` as Python would take it for a thread count.
fn py_int(v: &Value) -> Result<i64, RecipeError> {
    match v {
        Value::Integer(i) => Ok(*i),
        Value::Boolean(b) => Ok(*b as i64),
        Value::Float(f) if f.is_finite() => Ok(f.trunc() as i64),
        Value::String(s) => s.trim().parse().map_err(|_| RecipeError(format!("threads {} is not a number", py_repr_s(s)))),
        _ => rerr(format!("threads has type {}", type_name(v))),
    }
}

fn py_repr_s(s: &str) -> String {
    crate::pyish::py_repr_str(s)
}

/// `recipe2.candidate_args`: the command line + environment for candidate `index` (0-based) under a power
/// profile. Errors when the engine's flags are not pinned yet (pr / port / source engines), the model is not
/// downloaded, or a setting cannot be expressed for this engine.
pub fn candidate_args(
    doc: &Table,
    index: usize,
    port: u16,
    reg: &Registry,
    power_profile: Option<&str>,
    power_custom: Option<&Table>,
) -> Result<CandidateCmd, RecipeError> {
    let empty = Table::new();
    let c = doc
        .get("candidate")
        .and_then(Value::as_array)
        .and_then(|a| a.get(index))
        .and_then(Value::as_table)
        .ok_or_else(|| RecipeError(format!("no candidate {}", index + 1)))?;
    let eid = as_str(c.get("engine")).ok_or_else(|| RecipeError("candidate without an engine".into()))?;
    let eng = reg.get(eid).ok_or_else(|| RecipeError(format!("engine {} not in the registry", py_repr_s(eid))))?;
    if matches!(eng.state.as_str(), "pr" | "port" | "source") || eng.flags.is_empty() {
        return rerr(format!("{}: flags not pinned yet (engine state {})", eng.id, eng.state));
    }
    let model = table(doc, "model", &empty);
    let path0 = match model.get("paths") {
        Some(Value::Array(a)) if !a.is_empty() && truthy(a.first()) => py_str(&a[0]),
        _ => return rerr("model.paths is empty (download first)"),
    };
    let s = c.get("settings").and_then(Value::as_table).ok_or_else(|| RecipeError(format!("{}: settings missing", eng.id)))?;
    let f = |k: &str| -> Result<String, RecipeError> {
        eng.flags.get(k).cloned().ok_or_else(|| RecipeError(format!("{}: flag {} not in the registry", eng.id, k)))
    };
    let get_str = |k: &str, dflt: &str| -> String { s.get(k).map(py_str).unwrap_or_else(|| dflt.to_owned()) };
    let llama = eng.binary == "llama-server";

    let mut a: Vec<String> = vec![f("model")?, path0, f("port")?, port.to_string()];
    if llama {
        a.extend(["--host", "127.0.0.1", "--jinja"].map(String::from));
    }
    let knobs = power::resolve(power_profile, power_custom)?;
    let threads = match s.get("threads") {
        Some(v) => py_int(v)?,
        None => 6,
    };
    let applied = power::apply(eng, threads, &knobs);
    let ctx = s.get("ctx").map(py_str).ok_or_else(|| RecipeError(format!("{}: settings.ctx missing", eng.id)))?;
    a.extend([f("threads")?, applied.threads.to_string(), f("ctx")?, ctx]);
    let kv = get_str("kv", "f16");
    a.extend([f("kv")?, kv.clone(), f("kv_v")?, kv]);
    match eng.id.as_str() {
        "bmoe-cpu" => {
            let stream = get_str("stream", "odirect-lru");
            let Some(mode_flags) = stream_mode_flags(&stream).flatten() else {
                return rerr(format!("stream {} needs the iceland BMoE patches", stream));
            };
            a.extend(mode_flags.iter().map(|x| x.to_string()));
            if mode_flags.contains(&"--moe-stream") {
                a.extend([f("cache_mb")?, get_str("cache_mb", "0"), f("io_threads")?, get_str("io_threads", "4")]);
            }
            if truthy(s.get("row_stream")) && !a.iter().any(|x| x == "--row-stream") {
                a.extend(["--row-stream".into(), f("row_stream_mb")?, get_str("row_stream_mb", "64")]);
            }
        }
        "bmoe-vk" => {
            a.extend(["--moe-stream".into(), "--overlap".into()]);
            a.extend([f("devices")?, get_str("devices", "Vulkan0")]);
            a.extend([f("device_cache_mb")?, get_str("device_cache_mb", "0")]);
            a.extend([f("cache_mb")?, get_str("cache_mb", "0")]);
            a.extend([f("io_threads")?, get_str("io_threads", "4")]);
        }
        "llama-cpu" => a.extend([f("load_mode")?, get_str("load_mode", "mmap")]),
        "llama-vk" => {
            a.extend([f("gpu_layers")?, get_str("gpu_layers", "all")]);
            if truthy(s.get("cpu_moe")) {
                a.extend([f("cpu_moe")?, f("moe_cache_mib")?, get_str("moe_cache_mib", "0")]);
            }
            a.extend([f("load_mode")?, get_str("load_mode", "mmap")]);
        }
        _ => {}
    }
    if llama && as_str(s.get("tables")) == Some("flash") {
        if get_str("load_mode", "mmap") != "mmap" && eng.id != "llama-htp" {
            return rerr("tables on flash need load_mode mmap (llama.cpp lazy reads)");
        }
        a.extend([f("lazy_mode")?, "on".into()]);
    }
    // run-time add-ons (LoRA adapters, control vectors): llama-server only
    let list = |k: &str| -> Vec<String> {
        match model.get(k) {
            Some(Value::Array(v)) => v.iter().map(py_str).collect(),
            _ => Vec::new(),
        }
    };
    let (loras, cvs) = (list("lora"), list("control_vector"));
    if !loras.is_empty() || !cvs.is_empty() {
        if !llama {
            return rerr(format!("{} cannot apply a LoRA / control vector", eng.id));
        }
        for p in &loras {
            a.extend([f("lora")?, p.clone()]);
        }
        if !cvs.is_empty() {
            let scale = model.get("control_vector_scale").map(py_str).unwrap_or_else(|| py_float(1.0));
            let joined = cvs.iter().map(|p| format!("{}:{}", p, scale)).collect::<Vec<_>>().join(",");
            a.extend([f("control_vector")?, joined]);
        }
    } else if eng.id == "llama-htp" {
        // the reference attaches this branch to the add-on test: with a LoRA / control vector the NPU engine
        // gets no -ngl / --device (kept as is; the golden files check it)
        a.extend([f("gpu_layers")?, get_str("gpu_layers", "all"), f("device")?, get_str("device", "HTP0")]);
    }
    let sp = get_str("spec", "none");
    if eng.binary == "bmoe-server" {
        match sp.as_str() {
            "mtp" => a.push("--mtp".into()),
            "ngram" => a.push("--ngram".into()),
            _ => {}
        }
        if sp != "none" && truthy(s.get("draft")) {
            a.extend([f("draft")?, get_str("draft", "")]);
        }
    } else {
        match sp.as_str() {
            "mtp" => a.extend(["--spec-type".into(), "draft-mtp".into()]),
            "ngram" => a.extend(["--spec-type".into(), "ngram-simple".into()]),
            _ => {}
        }
        if sp == "mtp" && truthy(s.get("draft")) {
            a.extend([f("draft")?, get_str("draft", "")]);
        }
        if !truthy(model.get("mmproj")) {
            a.push("--no-mmproj".into());
        }
    }
    if truthy(model.get("mmproj")) {
        a.extend([f("mmproj")?, py_str(&model["mmproj"])]);
    }
    let mut env = eng.env.clone();
    env.extend(applied.env);
    a.extend(applied.args);
    Ok(CandidateCmd { engine: eng.id.clone(), args: a, env })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_engine_is_refused() {
        let reg = Registry::embedded().unwrap();
        let doc = loads("[model]\npaths=[\"/m.gguf\"]\n[[candidate]]\nengine=\"hexpiston\"\nsettings={ctx=4096}\n").unwrap();
        let e = candidate_args(&doc, 0, 8765, &reg, None, None).unwrap_err();
        assert_eq!(e.0, "hexpiston: flags not pinned yet (engine state port)");
    }

    #[test]
    fn json_recipe_reads_like_toml() {
        let reg = Registry::embedded().unwrap();
        let j = loads_json(r#"{"model":{"paths":["/m.gguf"]},"candidate":[{"engine":"llama-cpu","settings":{"ctx":4096}}]}"#)
            .unwrap();
        let t = loads("[model]\npaths=[\"/m.gguf\"]\n[[candidate]]\nengine=\"llama-cpu\"\nsettings={ctx=4096}\n").unwrap();
        assert_eq!(
            candidate_args(&j, 0, 1, &reg, None, None).unwrap(),
            candidate_args(&t, 0, 1, &reg, None, None).unwrap()
        );
    }
}
