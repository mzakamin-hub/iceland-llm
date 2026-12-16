//! Engine registry (`llm/recipe/iceland_recipe/registry/engines.toml`, format 1).
//!
//! The registry file is embedded at build time from the Python package, so the two never drift; a different
//! file can be loaded with [`Registry::load`]. The schema check ports the typed-field part of
//! `registry.check_doc`; the source and recorded-`--help` checks stay in the Python tests (D1).

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use toml::{Table, Value};

use crate::pyish::{py_repr, type_name};

/// The registry as shipped in the Python package (single source of truth).
pub const EMBEDDED: &str = include_str!("../../../../llm/recipe/iceland_recipe/registry/engines.toml");

pub const CHIPS: [&str; 3] = ["cpu", "gpu", "npu"];
pub const STATES: [&str; 5] = ["built", "prepared", "source", "pr", "port"];
pub const APIS: [&str; 2] = ["openai", "adapter"];
pub const ON_UNSUPPORTED: [&str; 2] = ["cpu", "refuse"];

const FIELDS: &[(&str, &str)] = &[
    ("id", "str"),
    ("name", "str"),
    ("binary", "str"),
    ("bin_dir", "str"),
    ("version", "str"),
    ("source", "str"),
    ("licence", "str"),
    ("state", "str"),
    ("formats", "list"),
    ("archs", "list"),
    ("on_unsupported", "str"),
    ("api", "str"),
    ("help", "str"),
    ("lossless", "bool"),
    ("lossy_modes", "list"),
    ("spec", "list"),
    ("requires", "list"),
    ("types", "dict"),
    ("phases", "dict"),
    ("streaming", "dict"),
    ("limits", "dict"),
    ("flags", "dict"),
    ("sources", "dict"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryError(pub String);

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RegistryError {}

/// One `[[engine]]` entry: the facts the launcher needs.
#[derive(Debug, Clone)]
pub struct Engine {
    pub id: String,
    pub name: String,
    pub binary: String,
    pub bin_dir: String,
    pub state: String,
    pub api: String,
    pub requires: Vec<String>,
    pub spec: Vec<String>,
    pub prefill: Vec<String>,
    pub decode: Vec<String>,
    pub flags: BTreeMap<String, String>,
    pub env: BTreeMap<String, String>,
    pub max_ctx: i64,
}

impl Engine {
    /// Main chip that reads the prompt (first listed).
    pub fn prefill_chip(&self) -> &str {
        self.prefill.first().map(String::as_str).unwrap_or("cpu")
    }

    /// Main chip that writes the answer (first listed).
    pub fn decode_chip(&self) -> &str {
        self.decode.first().map(String::as_str).unwrap_or("cpu")
    }

    /// `"npu" in phases.prefill + phases.decode`.
    pub fn uses_npu(&self) -> bool {
        self.prefill.iter().chain(self.decode.iter()).any(|c| c == "npu")
    }
}

#[derive(Debug, Clone, Default)]
pub struct Registry {
    engines: BTreeMap<String, Engine>,
}

fn strings(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect())
        .unwrap_or_default()
}

fn string_map(v: Option<&Value>) -> BTreeMap<String, String> {
    v.and_then(Value::as_table)
        .map(|t| t.iter().filter_map(|(k, x)| x.as_str().map(|s| (k.clone(), s.to_owned()))).collect())
        .unwrap_or_default()
}

fn id_ok(id: &str) -> bool {
    let b = id.as_bytes();
    !b.is_empty()
        && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit())
        && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-')
}

/// Typed-field part of `registry.check_doc` (same messages).
pub fn check_doc(doc: &Table) -> Vec<String> {
    let mut errs = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let engines = doc.get("engine").and_then(Value::as_array).cloned().unwrap_or_default();
    for (i, ev) in engines.iter().enumerate() {
        let Some(e) = ev.as_table() else {
            errs.push(format!("engine[{}]: not a table", i));
            continue;
        };
        let wher = e.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned)
            .unwrap_or_else(|| format!("engine[{}]", i));
        let n0 = errs.len();
        for (k, t) in FIELDS {
            match e.get(*k) {
                None => errs.push(format!("{}: missing {}", wher, k)),
                Some(v) if type_name(v) != *t => errs.push(format!("{}: {} has type {}", wher, k, type_name(v))),
                _ => {}
            }
        }
        if errs.len() > n0 {
            continue;
        }
        let id = e["id"].as_str().unwrap_or_default();
        if !id_ok(id) {
            errs.push(format!("{}: bad id", wher));
        }
        if !seen.insert(id.to_owned()) {
            errs.push(format!("{}: duplicate id", wher));
        }
        let s = |k: &str| e[k].as_str().unwrap_or_default().to_owned();
        if !STATES.contains(&s("state").as_str()) {
            errs.push(format!("{}: state {} unknown", wher, py_repr(e.get("state"))));
        }
        if !APIS.contains(&s("api").as_str()) {
            errs.push(format!("{}: api {} unknown", wher, py_repr(e.get("api"))));
        }
        if !ON_UNSUPPORTED.contains(&s("on_unsupported").as_str()) {
            errs.push(format!("{}: on_unsupported {} unknown", wher, py_repr(e.get("on_unsupported"))));
        }
        let types = e["types"].as_table().cloned().unwrap_or_default();
        for chip in types.keys() {
            if !CHIPS.contains(&chip.as_str()) {
                errs.push(format!("{}: types.{} is no chip", wher, chip));
            }
        }
        let phases = e["phases"].as_table().cloned().unwrap_or_default();
        for ph in ["prefill", "decode"] {
            let chips = strings(phases.get(ph));
            let n = phases.get(ph).and_then(Value::as_array).map(|a| a.len()).unwrap_or(0);
            if chips.is_empty() || chips.len() != n || chips.iter().any(|c| !CHIPS.contains(&c.as_str())) {
                errs.push(format!("{}: phases.{} must list chips", wher, ph));
            } else if !types.contains_key(&chips[0]) {
                errs.push(format!("{}: phases.{} chip {} has no types list", wher, ph, chips[0]));
            }
        }
        let lim = e["limits"].as_table().cloned().unwrap_or_default();
        for (k, t) in [("max_ctx", "int"), ("greedy_only", "bool"), ("vision", "bool")] {
            if lim.get(k).map(type_name) != Some(t) {
                errs.push(format!("{}: limits.{} missing", wher, k));
            }
        }
    }
    if seen.is_empty() {
        errs.push("no engines".into());
    }
    errs
}

impl Registry {
    /// The registry embedded at build time.
    pub fn embedded() -> Result<Self, RegistryError> {
        Self::from_toml(EMBEDDED)
    }

    pub fn load(path: &Path) -> Result<Self, RegistryError> {
        let text = std::fs::read_to_string(path).map_err(|e| RegistryError(format!("{}: {}", path.display(), e)))?;
        Self::from_toml(&text)
    }

    pub fn from_toml(text: &str) -> Result<Self, RegistryError> {
        let doc: Table = toml::from_str(text).map_err(|e| RegistryError(format!("registry: {}", e)))?;
        if doc.get("format").and_then(Value::as_integer) != Some(1) {
            return Err(RegistryError(format!("registry format {} unsupported", py_repr(doc.get("format")))));
        }
        let errs = check_doc(&doc);
        if !errs.is_empty() {
            return Err(RegistryError(errs.join("; ")));
        }
        let mut engines = BTreeMap::new();
        for ev in doc["engine"].as_array().into_iter().flatten() {
            let e = ev.as_table().expect("checked");
            let s = |k: &str| e.get(k).and_then(Value::as_str).unwrap_or_default().to_owned();
            let phases = e.get("phases").and_then(Value::as_table);
            let eng = Engine {
                id: s("id"),
                name: s("name"),
                binary: s("binary"),
                bin_dir: s("bin_dir"),
                state: s("state"),
                api: s("api"),
                requires: strings(e.get("requires")),
                spec: strings(e.get("spec")),
                prefill: strings(phases.and_then(|p| p.get("prefill"))),
                decode: strings(phases.and_then(|p| p.get("decode"))),
                flags: string_map(e.get("flags")),
                env: string_map(e.get("env")),
                max_ctx: e
                    .get("limits")
                    .and_then(|l| l.get("max_ctx"))
                    .and_then(Value::as_integer)
                    .unwrap_or(0),
            };
            engines.insert(eng.id.clone(), eng);
        }
        Ok(Registry { engines })
    }

    pub fn get(&self, id: &str) -> Option<&Engine> {
        self.engines.get(id)
    }

    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.engines.keys().map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.engines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.engines.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_registry_loads() {
        let r = Registry::embedded().unwrap();
        assert!(r.len() >= 8);
        let htp = r.get("llama-htp").unwrap();
        assert!(htp.uses_npu());
        assert_eq!(htp.env.get("GGML_HEXAGON_DMA64").map(String::as_str), Some("0"));
        assert_eq!(r.get("bmoe-vk").unwrap().decode_chip(), "gpu");
        assert!(!r.get("llama-cpu").unwrap().uses_npu());
    }

    #[test]
    fn schema_errors_are_reported() {
        let bad = "format = 1\n[[engine]]\nid = \"Bad Id\"\n";
        let e = Registry::from_toml(bad).unwrap_err();
        assert!(e.0.contains("missing name"), "{}", e);
        assert!(Registry::from_toml("format = 2\n").unwrap_err().0.contains("format 2 unsupported"));
    }
}
