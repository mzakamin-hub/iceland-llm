//! Device profile v2 requirement checks (`profile.requirement`): registry `requires` names answered as
//! ok / missing / unknown from the cached profile JSON (`~/.cache/iceland-llm/profile.json`, written by the
//! Python `probe`). The probes themselves are not ported in phase 1.

use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Req {
    Ok,
    Missing,
    Unknown,
}

impl Req {
    pub fn as_str(self) -> &'static str {
        match self {
            Req::Ok => "ok",
            Req::Missing => "missing",
            Req::Unknown => "unknown",
        }
    }
}

fn field<'a>(profile: &'a Value, key: &str) -> Option<&'a Value> {
    profile.get("fields").and_then(|f| f.get(key))
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) if n.is_f64() => crate::pyish::py_float(n.as_f64().unwrap_or(0.0)),
        other => other.to_string(),
    }
}

/// `profile.value`: the field's value, or `default` when absent / None.
pub fn value<'a>(profile: &'a Value, key: &str) -> Option<&'a Value> {
    field(profile, key).and_then(|f| f.get("value")).filter(|v| !v.is_null())
}

fn source<'a>(f: &'a Value) -> &'a str {
    f.get("source").and_then(Value::as_str).unwrap_or("")
}

/// `_vt`: version tuple of the dotted parts that are digits.
fn vt(s: &str) -> Vec<u64> {
    s.split('.').filter(|p| crate::pyish::isdigit(p)).filter_map(|p| p.parse().ok()).collect()
}

/// `^(?P<key>[a-z0-9_.:-]+?)(?:(?P<op>>=)(?P<ver>[\d.]+))?$`
fn parse_req(name: &str) -> Option<(&str, Option<&str>)> {
    let key_ok = |k: &str| {
        !k.is_empty() && k.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"_.:-".contains(&b))
    };
    if let Some((k, v)) = name.split_once(">=") {
        if key_ok(k) && !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
            return Some((k, Some(v)));
        }
        return None;
    }
    key_ok(name).then_some((name, None))
}

/// `profile.requirement(profile, name)` -> (status, why).
pub fn requirement(profile: &Value, name: &str) -> (Req, String) {
    let Some((key, ver)) = parse_req(name) else {
        return (Req::Unknown, format!("bad requirement {}", crate::pyish::py_repr_str(name)));
    };
    if key == "vulkan.turnip" {
        let f = field(profile, "vulkan.driver");
        let Some(f) = f.filter(|f| source(f) != "unknown") else {
            return (Req::Unknown, "Vulkan not probed yet".into());
        };
        let drv = f.get("value");
        if drv.and_then(Value::as_str) != Some("turnip") {
            let shown = if truthy(drv) { py_str(drv.unwrap()) } else { "none".into() };
            return (Req::Missing, format!("Vulkan driver is {}, not turnip", shown));
        }
        let mesa = value(profile, "vulkan.mesa");
        if let Some(ver) = ver {
            let have = mesa.map(py_str).unwrap_or_default();
            if have.is_empty() || vt(&have) < vt(ver) {
                return (Req::Missing, format!("turnip Mesa {} < {}", if have.is_empty() { "?" } else { &have }, ver));
            }
        }
        return (Req::Ok, format!("turnip Mesa {}", mesa.map(py_str).unwrap_or_else(|| "?".into())));
    }
    let f = field(profile, key).filter(|f| source(f) != "unknown");
    let Some(f) = f else {
        let mut hint = match key {
            "fastrpc.extended_maps" => Some("run the S2.4 mapping probe"),
            "fastrpc.cdsp" => Some("run fastrpc_test"),
            _ => None,
        };
        if key.starts_with("skel:") {
            hint = Some("the skel is built locally with the Hexagon SDK");
        }
        return (Req::Unknown, format!("{} not probed{}", key, hint.map(|h| format!(": {}", h)).unwrap_or_default()));
    };
    if truthy(f.get("value")) {
        return (Req::Ok, key.to_owned());
    }
    let mut why = match key {
        "fastrpc.extended_maps" => "no extended maps on this boot (F5 boot needed)".to_owned(),
        "fastrpc.cdsp" => "no unsigned CDSP session".to_owned(),
        _ => format!("{} missing", key),
    };
    if let Some(s) = key.strip_prefix("skel:") {
        why = format!("skel {} not installed (local SDK build)", s);
    }
    (Req::Missing, why)
}
