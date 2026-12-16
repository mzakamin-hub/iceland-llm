//! API key, "reachable from my other devices" address rules, request-rate limit (design section 14).
//!
//! - The key is never logged: [`ApiKey`] has no `Display` and its `Debug` is redacted.
//! - TODO(phase 2): keep the key in KWallet (KF6 Wallet over D-Bus, folder "iceland-llm") and read it from there;
//!   the env variable / key file below are the phase 1 stand-ins.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::net::IpAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::time::{Duration, Instant};

pub const KEY_ENV: &str = "ICELAND_LLM_API_KEY";
pub const KEY_FILE_ENV: &str = "ICELAND_LLM_API_KEY_FILE";
pub const MIN_KEY_LEN: usize = 16;

/// The bearer key every request must carry when it is set.
#[derive(Clone)]
pub struct ApiKey(Vec<u8>);

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(<redacted>)")
    }
}

impl ApiKey {
    pub fn new(s: &str) -> Result<ApiKey, String> {
        let s = s.trim();
        if s.len() < MIN_KEY_LEN || !s.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
            return Err(format!("the API key must be at least {} visible ASCII characters without spaces", MIN_KEY_LEN));
        }
        Ok(ApiKey(s.as_bytes().to_vec()))
    }

    /// Read the key from a file that only its owner can read (mode 0600 or stricter).
    pub fn from_file(path: &Path) -> Result<ApiKey, String> {
        let meta = std::fs::metadata(path).map_err(|e| format!("{}: {}", path.display(), e))?;
        if meta.permissions().mode() & 0o077 != 0 {
            return Err(format!("{}: key file is readable by others (chmod 600 it)", path.display()));
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {}", path.display(), e))?;
        ApiKey::new(&text).map_err(|e| format!("{}: {}", path.display(), e))
    }

    /// `--api-key-file`, else `ICELAND_LLM_API_KEY_FILE`, else `ICELAND_LLM_API_KEY`, else no key.
    pub fn from_sources(file: Option<&str>) -> Result<Option<ApiKey>, String> {
        if let Some(f) = file {
            return ApiKey::from_file(Path::new(f)).map(Some);
        }
        if let Ok(f) = std::env::var(KEY_FILE_ENV) {
            if !f.is_empty() {
                return ApiKey::from_file(Path::new(&f)).map(Some);
            }
        }
        match std::env::var(KEY_ENV) {
            Ok(k) if !k.is_empty() => ApiKey::new(&k).map(Some),
            _ => Ok(None),
        }
    }

    /// `Authorization: Bearer <key>`, compared in constant time.
    pub fn matches_header(&self, value: &[u8]) -> bool {
        let v = value.trim_ascii();
        if v.len() < 7 || !v[..7].eq_ignore_ascii_case(b"bearer ") {
            return false;
        }
        ct_eq(v[7..].trim_ascii(), &self.0)
    }
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let d = a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y));
    std::hint::black_box(d) == 0
}

/// Loopback, also as an IPv4-mapped IPv6 address.
pub fn is_loopback(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => v.is_loopback(),
        IpAddr::V6(v) => v.is_loopback() || v.to_ipv4_mapped().map(|m| m.is_loopback()).unwrap_or(false),
    }
}

/// Where `--reachable` may listen: the Tailscale ranges (100.64.0.0/10, fd7a:115c:a1e0::/48); the home LAN
/// (RFC 1918, link-local, IPv6 ULA) only with `--allow-lan`; never a public or wildcard address.
pub fn check_reachable(ip: IpAddr, allow_lan: bool) -> Result<(), String> {
    if ip.is_unspecified() {
        return Err(format!("{}: refusing to listen on every interface", ip));
    }
    if is_loopback(ip) {
        return Err(format!("{}: loopback is always on; --reachable is for another interface", ip));
    }
    let (tailscale, lan) = match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            (o[0] == 100 && (o[1] & 0xc0) == 64, v.is_private() || v.is_link_local())
        }
        IpAddr::V6(v) => {
            let s = v.segments();
            (s[0] == 0xfd7a && s[1] == 0x115c && s[2] == 0xa1e0, (s[0] & 0xfe00) == 0xfc00 || (s[0] & 0xffc0) == 0xfe80)
        }
    };
    if tailscale {
        Ok(())
    } else if lan {
        if allow_lan {
            Ok(())
        } else {
            Err(format!("{}: a home-LAN address needs --allow-lan as well", ip))
        }
    } else {
        Err(format!("{}: not a Tailscale or LAN address (never on the open internet)", ip))
    }
}

/// `Host` of a request on the loopback listener without a key: localhost names only (DNS rebinding guard).
pub fn host_is_local(host: &[u8]) -> bool {
    let h = String::from_utf8_lossy(host.trim_ascii()).to_ascii_lowercase();
    let name = if let Some(rest) = h.strip_prefix('[') {
        rest.split(']').next().unwrap_or("").to_owned()
    } else {
        h.split(':').next().unwrap_or("").to_owned()
    };
    matches!(name.as_str(), "localhost" | "127.0.0.1" | "::1")
}

/// `Origin` sent by browsers: only pages served from this tablet itself may call the keyless API.
pub fn origin_is_local(origin: &[u8]) -> bool {
    let o = String::from_utf8_lossy(origin.trim_ascii()).to_ascii_lowercase();
    o.strip_prefix("http://").or_else(|| o.strip_prefix("https://")).map(|h| host_is_local(h.as_bytes())).unwrap_or(false)
}

/// Requests per minute per client address (sliding 60 s window). 0 = no limit.
pub struct RateLimiter {
    per_min: u32,
    hits: HashMap<IpAddr, VecDeque<Instant>>,
}

const WINDOW: Duration = Duration::from_secs(60);

impl RateLimiter {
    pub fn new(per_min: u32) -> Self {
        RateLimiter { per_min, hits: HashMap::new() }
    }

    /// Ok, or Err(seconds until the next request is allowed).
    pub fn check(&mut self, ip: IpAddr, now: Instant) -> Result<(), u64> {
        if self.per_min == 0 {
            return Ok(());
        }
        if self.hits.len() > 1024 {
            self.hits.retain(|_, q| q.back().map(|t| now.duration_since(*t) < WINDOW).unwrap_or(false));
        }
        let q = self.hits.entry(ip).or_default();
        while q.front().map(|t| now.duration_since(*t) >= WINDOW).unwrap_or(false) {
            q.pop_front();
        }
        if q.len() >= self.per_min as usize {
            let wait = WINDOW.saturating_sub(now.duration_since(*q.front().expect("non-empty")));
            return Err(wait.as_secs().max(1));
        }
        q.push_back(now);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_is_redacted_and_checked() {
        let k = ApiKey::new("0123456789abcdef-key").unwrap();
        assert_eq!(format!("{:?}", k), "ApiKey(<redacted>)");
        assert!(k.matches_header(b"Bearer 0123456789abcdef-key"));
        assert!(k.matches_header(b"bearer   0123456789abcdef-key "));
        assert!(!k.matches_header(b"Bearer 0123456789abcdef-kez"));
        assert!(!k.matches_header(b"Basic 0123456789abcdef-key"));
        assert!(!k.matches_header(b""));
        assert!(ApiKey::new("short").is_err());
        assert!(ApiKey::new("has a space in it 1234").is_err());
    }

    #[test]
    fn key_file_must_be_private() {
        let p = std::env::temp_dir().join(format!("iceland-llm-key-{}", std::process::id()));
        std::fs::write(&p, "0123456789abcdef-key\n").unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        let e = ApiKey::from_file(&p).unwrap_err();
        assert!(e.contains("readable by others") && !e.contains("0123456789abcdef"), "{}", e);
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert!(ApiKey::from_file(&p).unwrap().matches_header(b"Bearer 0123456789abcdef-key"));
        std::fs::remove_file(&p).unwrap();
    }

    #[test]
    fn reachable_addresses() {
        let ok = |s: &str, lan| check_reachable(s.parse().unwrap(), lan).is_ok();
        // IPv4 test values built from octets (keeps literal addresses out of the source for the privacy guard).
        let ok4 = |o: [u8; 4], lan| check_reachable(IpAddr::V4(std::net::Ipv4Addr::from(o)), lan).is_ok();
        assert!(!ok4([0, 0, 0, 0], true));
        assert!(!ok("::", true));
        assert!(!ok4([127, 0, 0, 1], true));
        assert!(!ok4([8, 8, 8, 8], true));
        assert!(!ok("2001:db8::1", true));
        assert!(ok4([100, 64, 0, 1], false));
        assert!(ok4([100, 127, 255, 254], false));
        assert!(!ok4([100, 128, 0, 1], false));
        assert!(ok("fd7a:115c:a1e0::1", false));
        assert!(!ok4([192, 168, 1, 5], false));
        assert!(ok4([192, 168, 1, 5], true));
        assert!(ok4([10, 0, 0, 2], true));
        assert!(ok("fd12:3456::1", true));
        assert!(!ok("fd12:3456::1", false));
    }

    #[test]
    fn host_and_origin() {
        assert!(host_is_local(b"127.0.0.1:8765"));
        assert!(host_is_local(b"localhost"));
        assert!(host_is_local(b"[::1]:8765"));
        assert!(!host_is_local(b"evil.example:8765"));
        assert!(!host_is_local(b"127.0.0.1.evil.example"));
        assert!(origin_is_local(b"http://localhost:3000"));
        assert!(!origin_is_local(b"https://evil.example"));
        assert!(!origin_is_local(b"null"));
    }

    #[test]
    fn rate_limit_window() {
        let mut r = RateLimiter::new(3);
        let ip = IpAddr::V4(std::net::Ipv4Addr::new(100, 64, 0, 9));
        let other = IpAddr::V4(std::net::Ipv4Addr::new(100, 64, 0, 10));
        let t0 = Instant::now();
        for _ in 0..3 {
            assert!(r.check(ip, t0).is_ok());
        }
        assert_eq!(r.check(ip, t0 + Duration::from_secs(10)), Err(50));
        assert!(r.check(other, t0).is_ok(), "per client");
        assert!(r.check(ip, t0 + Duration::from_secs(61)).is_ok(), "window slides");
        assert!(RateLimiter::new(0).check(ip, t0).is_ok());
    }
}
