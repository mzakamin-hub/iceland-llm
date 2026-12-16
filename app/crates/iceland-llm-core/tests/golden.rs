//! The Python reference is the oracle: `app/tests/gen_golden.py` records what `iceland_recipe` answers for
//! hand-written recipes (fake model paths); the port must give the same answers.

use std::path::PathBuf;

use iceland_llm_core::{power, profile, recipe, registry::Registry};
use serde_json::Value as J;

fn golden() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden")
}

fn read(name: &str) -> J {
    let p = golden().join(name);
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {}", p.display(), e))).unwrap()
}

fn custom(v: &J) -> Option<toml::Table> {
    if v.is_null() {
        None
    } else {
        Some(serde_json::from_value(v.clone()).unwrap())
    }
}

#[test]
fn candidate_args_match_python() {
    let reg = Registry::embedded().unwrap();
    let rows = read("candidate_args.json");
    let mut n = 0;
    for r in rows.as_array().unwrap() {
        let name = r["recipe"].as_str().unwrap();
        let doc = recipe::load_path(&golden().join("recipes").join(format!("{}.toml", name))).unwrap();
        let i = r["index"].as_u64().unwrap() as usize;
        let port = r["port"].as_u64().unwrap() as u16;
        let got = recipe::candidate_args(&doc, i, port, &reg, r["power"].as_str(), custom(&r["custom"]).as_ref());
        let what = format!("{} #{} {}", name, i, r["power"]);
        match (&r.get("result"), got) {
            (Some(want), Ok(cmd)) => assert_eq!(&cmd.to_json(), *want, "{}", what),
            (None, Err(e)) => {
                let kind = r["error"]["kind"].as_str().unwrap();
                if kind == "RecipeError" || kind == "PowerError" {
                    assert_eq!(e.0, r["error"]["message"].as_str().unwrap(), "{}", what);
                }
            }
            (Some(_), Err(e)) => panic!("{}: Rust refused ({}), Python ran", what, e),
            (None, Ok(cmd)) => panic!("{}: Rust ran {:?}, Python refused {}", what, cmd.args, r["error"]),
        }
        n += 1;
    }
    assert!(n >= 60, "only {} rows", n);
}

#[test]
fn validate_matches_python() {
    let reg = Registry::embedded().unwrap();
    for r in read("validate.json").as_array().unwrap() {
        let name = r["recipe"].as_str().unwrap();
        let doc = recipe::load_path(&golden().join("recipes").join(format!("{}.toml", name))).unwrap();
        let mut got = recipe::validate(&doc, &reg);
        let mut want: Vec<String> =
            r["errors"].as_array().unwrap().iter().map(|e| e.as_str().unwrap().to_owned()).collect();
        // settings tables iterate in file order in Python and sorted in toml::Table: compare as sets
        got.sort();
        want.sort();
        assert_eq!(got, want, "{}", name);
    }
}

#[test]
fn power_resolve_matches_python() {
    for r in read("power.json").as_array().unwrap() {
        let got = power::resolve(r["profile"].as_str(), custom(&r["custom"]).as_ref());
        match (r.get("knobs"), got) {
            (Some(k), Ok(knobs)) => assert_eq!(&knobs.to_json(), k, "{}", r),
            (None, Err(e)) => assert_eq!(e.0, r["error"].as_str().unwrap(), "{}", r),
            (_, got) => panic!("{} -> {:?}", r, got),
        }
    }
}

#[test]
fn power_apply_matches_python() {
    let reg = Registry::embedded().unwrap();
    for r in read("apply.json").as_array().unwrap() {
        let eng = reg.get(r["engine"].as_str().unwrap()).unwrap();
        let k = power::resolve(r["profile"].as_str(), None).unwrap();
        let a = power::apply(eng, r["threads"].as_i64().unwrap(), &k);
        let got = serde_json::json!({"threads": a.threads, "args": a.args, "env": a.env});
        assert_eq!(got, r["result"], "{}", r);
    }
}

#[test]
fn requirement_matches_python() {
    for r in read("requirement.json").as_array().unwrap() {
        let p = read(&format!("profiles/{}.json", r["profile"].as_str().unwrap()));
        let (st, why) = profile::requirement(&p, r["name"].as_str().unwrap());
        assert_eq!((st.as_str(), why.as_str()), (r["status"].as_str().unwrap(), r["why"].as_str().unwrap()), "{}", r);
    }
}
