//! iceland-llm core (phase 1, no UI).
//!
//! A Rust port of the Python reference `llm/recipe/iceland_recipe` (the test oracle, see `app/tests/golden/`):
//!
//! - [`power`]: the Everyday / Performance / Custom power profiles (`power.py`), same knobs, names and limits;
//! - [`registry`]: the engine registry (`registry/engines.toml`, embedded at build time);
//! - [`recipe`]: recipe format 2 reading, `validate` and `candidate_args` (`recipe2.py`);
//! - [`profile`]: device-profile requirement checks (`profile.requirement`);
//! - [`launcher`]: candidate chain with `/health` wait, 4-token smoke and fallback, status file (`launch.py`);
//! - [`http`]: the tiny HTTP/1.1 client the launcher needs (loopback only);
//! - [`signals`]: SIGTERM / SIGINT / SIGHUP handling by a `sigwait` thread (no handler, no polling).

pub mod http;
pub mod launcher;
pub mod power;
pub mod profile;
pub mod pyish;
pub mod recipe;
pub mod registry;
pub mod signals;
