//! Python semantics the port has to keep so that its answers (arguments, error texts) match the reference:
//! truthiness, `str()`, `repr()`, `type().__name__` and float formatting, over TOML values.

use toml::Value;

/// Python truthiness of `d.get(k)`.
pub fn truthy(v: Option<&Value>) -> bool {
    match v {
        None => false,
        Some(Value::Boolean(b)) => *b,
        Some(Value::Integer(i)) => *i != 0,
        Some(Value::Float(f)) => *f != 0.0,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Table(t)) => !t.is_empty(),
        Some(Value::Datetime(_)) => true,
    }
}

/// `type(v).__name__` of the value as Python's tomllib would load it.
pub fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Boolean(_) => "bool",
        Value::Integer(_) => "int",
        Value::Float(_) => "float",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Table(_) => "dict",
        Value::Datetime(_) => "datetime",
    }
}

/// Python `repr(float)` (shortest round trip; exponent form outside 1e-4 .. 1e16).
pub fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let a = f.abs();
    if a != 0.0 && !(1e-4..1e16).contains(&a) {
        let s = format!("{:e}", f);
        let (mant, exp) = s.split_once('e').unwrap_or((&s, "0"));
        let e: i32 = exp.parse().unwrap_or(0);
        return format!("{}e{}{:02}", mant, if e < 0 { '-' } else { '+' }, e.abs());
    }
    let s = format!("{}", f);
    if s.contains('.') {
        s
    } else {
        s + ".0"
    }
}

/// Python `repr(str)`.
pub fn py_repr_str(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(q);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// Python `str(v)`.
pub fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Integer(i) => i.to_string(),
        Value::Float(f) => py_float(*f),
        Value::Boolean(b) => if *b { "True" } else { "False" }.into(),
        Value::Array(a) => format!("[{}]", a.iter().map(|x| py_repr(Some(x))).collect::<Vec<_>>().join(", ")),
        Value::Table(t) => format!(
            "{{{}}}",
            t.iter().map(|(k, x)| format!("{}: {}", py_repr_str(k), py_repr(Some(x)))).collect::<Vec<_>>().join(", ")
        ),
        Value::Datetime(d) => d.to_string(),
    }
}

/// Python `repr(d.get(k))` (`None` when absent).
pub fn py_repr(v: Option<&Value>) -> String {
    match v {
        None => "None".into(),
        Some(Value::String(s)) => py_repr_str(s),
        Some(x) => py_str(x),
    }
}

/// A number as Python compares it (bool counts as 0 / 1, as `bool` is an `int` there).
pub fn num(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Integer(i)) => Some(*i as f64),
        Some(Value::Float(f)) => Some(*f),
        Some(Value::Boolean(b)) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// `str.isdigit()` for ASCII (non-empty, digits only).
pub fn isdigit(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// `isdigit(s) and lo <= int(s) <= hi` without overflow.
pub fn digits_in(s: &str, lo: u64, hi: u64) -> bool {
    isdigit(s) && s.parse::<u64>().map(|n| (lo..=hi).contains(&n)).unwrap_or(false)
}

/// A value as a string slice when it is a string.
pub fn as_str(v: Option<&Value>) -> Option<&str> {
    v.and_then(Value::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_like_python() {
        assert_eq!(py_float(0.5), "0.5");
        assert_eq!(py_float(2.0), "2.0");
        assert_eq!(py_float(1e16), "1e+16");
        assert_eq!(py_float(1.5e-5), "1.5e-05");
        assert_eq!(py_float(42.0), "42.0");
    }

    #[test]
    fn repr_like_python() {
        assert_eq!(py_repr(None), "None");
        assert_eq!(py_repr(Some(&Value::String("x".into()))), "'x'");
        assert_eq!(py_repr(Some(&Value::String("it's".into()))), "\"it's\"");
        assert_eq!(py_str(&Value::Boolean(true)), "True");
    }
}
