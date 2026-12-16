//! The API front: one OpenAI-style endpoint (`127.0.0.1:8765/v1/*`) for every engine, forwarded to the
//! engine's own loopback port.
//!
//! Model: plain threads. Each listener has one thread parked in `accept(2)`; each connection gets a short-lived
//! thread that reads the request head, checks it (rate limit, key or local-only rules, path), forwards it with
//! `Connection: close` and copies the engine's answer back as it comes (SSE streaming works unbuffered). With no
//! request open nothing runs: no timers, no polling, no runtime. One engine serves one request at a time, so a
//! thread per connection is cheap here and avoids an async runtime (smaller binary, lower idle RSS).
//!
//! Phase 1 limits: one request per client connection (we answer `Connection: close`), request bodies need a
//! `Content-Length` (chunked uploads get 411).

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::auth::{self, ApiKey, RateLimiter};

const MAX_HEAD: usize = 64 * 1024;
const COPY_BUF: usize = 16 * 1024;
const CONN_STACK: usize = 256 * 1024;

#[derive(Debug, Clone)]
pub struct Config {
    pub upstream_port: u16,
    pub key: Option<ApiKey>,
    /// Requests per minute per non-loopback client (0 = no limit).
    pub rate_per_min: u32,
    pub max_body: usize,
    pub max_conns: usize,
    /// Time a client has to send its request head (and body).
    pub head_timeout: Duration,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            upstream_port: 8766,
            key: None,
            rate_per_min: 60,
            max_body: 32 << 20,
            max_conns: 64,
            head_timeout: Duration::from_secs(30),
        }
    }
}

pub struct Proxy {
    cfg: Config,
    limiter: Mutex<RateLimiter>,
    active: AtomicUsize,
    clients: Mutex<HashMap<IpAddr, usize>>,
}

/// Decrements the connection counters when a connection thread ends (also on panic).
struct ConnGuard<'a> {
    p: &'a Proxy,
    ip: IpAddr,
}

impl Drop for ConnGuard<'_> {
    fn drop(&mut self) {
        self.p.active.fetch_sub(1, Ordering::SeqCst);
        if let Ok(mut c) = self.p.clients.lock() {
            if let Some(n) = c.get_mut(&self.ip) {
                *n -= 1;
                if *n == 0 {
                    c.remove(&self.ip);
                }
            }
        }
    }
}

fn find_head_end(b: &[u8]) -> Option<usize> {
    b.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn respond(s: &mut TcpStream, code: u16, reason: &str, message: &str, extra: &[(&str, String)]) {
    let body = serde_json::json!({"error": {"message": message, "type": reason.to_ascii_lowercase().replace(' ', "_"), "code": code}})
        .to_string();
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        code,
        reason,
        body.len()
    );
    for (k, v) in extra {
        head.push_str(&format!("{}: {}\r\n", k, v));
    }
    head.push_str("\r\n");
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(body.as_bytes());
    let _ = s.shutdown(Shutdown::Write);
    // drain what the client still sends (an unread body would turn our close into a reset that can eat the
    // answer); bounded in time and size
    let _ = s.set_read_timeout(Some(Duration::from_secs(1)));
    let mut sink = [0u8; 4096];
    let mut left: usize = 64 * 1024;
    while left > 0 {
        match s.read(&mut sink) {
            Ok(0) | Err(_) => break,
            Ok(n) => left = left.saturating_sub(n),
        }
    }
}

/// Read until the end of an HTTP head; returns (buffer, head length) or None on EOF / error / too large.
fn read_head(s: &mut TcpStream) -> io::Result<Option<(Vec<u8>, usize)>> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    loop {
        let n = s.read(&mut tmp)?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(end) = find_head_end(&buf) {
            return Ok(Some((buf, end)));
        }
        if buf.len() > MAX_HEAD {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "head too large"));
        }
    }
}

const HOP_BY_HOP: [&str; 9] = [
    "connection",
    "keep-alive",
    "proxy-connection",
    "proxy-authorization",
    "proxy-authenticate",
    "te",
    "trailer",
    "upgrade",
    "transfer-encoding",
];

impl Proxy {
    pub fn new(cfg: Config) -> Arc<Proxy> {
        Arc::new(Proxy {
            limiter: Mutex::new(RateLimiter::new(cfg.rate_per_min)),
            cfg,
            active: AtomicUsize::new(0),
            clients: Mutex::new(HashMap::new()),
        })
    }

    /// Clients with an open request now (address, connections) for the UI's "connected now" list.
    #[allow(dead_code)] // used by the phase 2 UI
    pub fn clients_now(&self) -> Vec<(IpAddr, usize)> {
        self.clients.lock().map(|c| c.iter().map(|(k, v)| (*k, *v)).collect()).unwrap_or_default()
    }

    /// One thread parked in accept() for this listener.
    pub fn spawn_listener(self: &Arc<Self>, l: TcpListener) -> io::Result<JoinHandle<()>> {
        let me = self.clone();
        std::thread::Builder::new().name("api-accept".into()).stack_size(64 * 1024).spawn(move || {
            for conn in l.incoming() {
                let Ok(s) = conn else { continue };
                let Ok(peer) = s.peer_addr() else { continue };
                me.dispatch(s, peer);
            }
        })
    }

    fn dispatch(self: &Arc<Self>, mut s: TcpStream, peer: SocketAddr) {
        if self.active.fetch_add(1, Ordering::SeqCst) >= self.cfg.max_conns {
            self.active.fetch_sub(1, Ordering::SeqCst);
            respond(&mut s, 503, "Service Unavailable", "too many open connections", &[]);
            return;
        }
        if let Ok(mut c) = self.clients.lock() {
            *c.entry(peer.ip()).or_insert(0) += 1;
        }
        let me = self.clone();
        let r = std::thread::Builder::new().name("api-conn".into()).stack_size(CONN_STACK).spawn(move || {
            let _g = ConnGuard { p: &me, ip: peer.ip() };
            me.handle(s, peer);
        });
        if r.is_err() {
            // the closure (and its guard) never ran
            self.active.fetch_sub(1, Ordering::SeqCst);
            if let Ok(mut c) = self.clients.lock() {
                if let Some(n) = c.get_mut(&peer.ip()) {
                    *n -= 1;
                    if *n == 0 {
                        c.remove(&peer.ip());
                    }
                }
            }
        }
    }

    pub fn handle(&self, mut client: TcpStream, peer: SocketAddr) {
        let _ = client.set_nodelay(true);
        let _ = client.set_read_timeout(Some(self.cfg.head_timeout));
        let _ = client.set_write_timeout(Some(Duration::from_secs(120)));
        let (buf, head_len) = match read_head(&mut client) {
            Ok(Some(x)) => x,
            Ok(None) => return,
            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                return respond(&mut client, 431, "Request Header Fields Too Large", "request head too large", &[])
            }
            Err(_) => return,
        };
        let mut hs = [httparse::EMPTY_HEADER; 64];
        let mut req = httparse::Request::new(&mut hs);
        if !matches!(req.parse(&buf[..head_len]), Ok(httparse::Status::Complete(_))) {
            return respond(&mut client, 400, "Bad Request", "malformed request", &[]);
        }
        let method = req.method.unwrap_or("").to_owned();
        let path = req.path.unwrap_or("").to_owned();
        let headers: Vec<(String, Vec<u8>)> = req.headers.iter().map(|h| (h.name.to_owned(), h.value.to_vec())).collect();
        let header = |n: &str| headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(n)).map(|(_, v)| v.as_slice());

        // 1. rate limit (before the key check, so keys cannot be guessed at speed); loopback is exempt
        let ip = peer.ip();
        if !auth::is_loopback(ip) {
            let r = self.limiter.lock().map(|mut l| l.check(ip, Instant::now())).unwrap_or(Ok(()));
            if let Err(wait) = r {
                return respond(&mut client, 429, "Too Many Requests", "rate limit", &[("Retry-After", wait.to_string())]);
            }
        }
        // 2. key, or local-only without a key
        match &self.cfg.key {
            Some(k) => {
                if !header("authorization").map(|v| k.matches_header(v)).unwrap_or(false) {
                    return respond(
                        &mut client,
                        401,
                        "Unauthorized",
                        "missing or wrong API key",
                        &[("WWW-Authenticate", "Bearer".into())],
                    );
                }
            }
            None => {
                let local_host = header("host").map(auth::host_is_local).unwrap_or(false);
                let local_origin = header("origin").map(auth::origin_is_local).unwrap_or(true);
                if !auth::is_loopback(ip) || !local_host || !local_origin {
                    return respond(&mut client, 403, "Forbidden", "without an API key only this device may connect", &[]);
                }
            }
        }
        // 3. what we forward
        if !(path == "/v1" || path.starts_with("/v1/")) {
            return respond(&mut client, 404, "Not Found", "only /v1/* is served", &[]);
        }
        if !matches!(method.as_str(), "GET" | "POST" | "HEAD" | "OPTIONS" | "DELETE") {
            return respond(&mut client, 405, "Method Not Allowed", "method not allowed", &[]);
        }
        if header("transfer-encoding").is_some() {
            return respond(&mut client, 411, "Length Required", "send a Content-Length", &[]);
        }
        let len = match header("content-length").map(|v| std::str::from_utf8(v).ok().and_then(|s| s.trim().parse::<usize>().ok())) {
            None => 0,
            Some(Some(n)) => n,
            Some(None) => return respond(&mut client, 400, "Bad Request", "bad Content-Length", &[]),
        };
        if len > self.cfg.max_body {
            return respond(&mut client, 413, "Payload Too Large", "request body too large", &[]);
        }
        let mut body = buf[head_len..].to_vec();
        let mut tmp = vec![0u8; COPY_BUF];
        while body.len() < len {
            match client.read(&mut tmp) {
                Ok(0) | Err(_) => return,
                Ok(n) => body.extend_from_slice(&tmp[..n]),
            }
        }
        body.truncate(len);

        // 4. forward
        let up_addr = SocketAddr::from(([127, 0, 0, 1], self.cfg.upstream_port));
        let mut up = match TcpStream::connect_timeout(&up_addr, Duration::from_secs(2)) {
            Ok(u) => u,
            Err(_) => return respond(&mut client, 503, "Service Unavailable", "engine not running (starting or stopped)", &[]),
        };
        let _ = up.set_nodelay(true);
        let mut head = format!("{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n", method, path, self.cfg.upstream_port).into_bytes();
        for (k, v) in &headers {
            let lk = k.to_ascii_lowercase();
            // the key stays here: the engine never sees it
            if lk == "host" || lk == "authorization" || HOP_BY_HOP.contains(&lk.as_str()) {
                continue;
            }
            head.extend_from_slice(k.as_bytes());
            head.extend_from_slice(b": ");
            head.extend_from_slice(v);
            head.extend_from_slice(b"\r\n");
        }
        head.extend_from_slice(b"Connection: close\r\n\r\n");
        if up.write_all(&head).and_then(|_| up.write_all(&body)).is_err() {
            return respond(&mut client, 502, "Bad Gateway", "engine closed the connection", &[]);
        }
        drop(body);

        // 5. the answer: rewrite the head (Connection: close), then copy bytes as they come
        let (rbuf, rlen) = match read_head(&mut up) {
            Ok(Some(x)) => x,
            _ => return respond(&mut client, 502, "Bad Gateway", "no answer from the engine", &[]),
        };
        let mut rh = [httparse::EMPTY_HEADER; 64];
        let mut resp = httparse::Response::new(&mut rh);
        if !matches!(resp.parse(&rbuf[..rlen]), Ok(httparse::Status::Complete(_))) {
            return respond(&mut client, 502, "Bad Gateway", "malformed answer from the engine", &[]);
        }
        let mut out = format!("HTTP/1.1 {} {}\r\n", resp.code.unwrap_or(502), resp.reason.unwrap_or("")).into_bytes();
        for h in resp.headers.iter() {
            let lk = h.name.to_ascii_lowercase();
            if matches!(lk.as_str(), "connection" | "keep-alive" | "proxy-connection") {
                continue;
            }
            out.extend_from_slice(h.name.as_bytes());
            out.extend_from_slice(b": ");
            out.extend_from_slice(h.value);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"Connection: close\r\n\r\n");
        out.extend_from_slice(&rbuf[rlen..]);
        if client.write_all(&out).is_err() {
            return;
        }
        let _ = up.set_read_timeout(None); // long prompts: no byte for minutes is normal
        loop {
            match up.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    // a client that went away ends the request; the engine sees its socket close
                    if client.write_all(&tmp[..n]).is_err() {
                        break;
                    }
                }
            }
        }
        let _ = client.shutdown(Shutdown::Write);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    /// A fake engine: answers one request with an SSE stream; sends the request it saw back to the test.
    fn fake_engine() -> (u16, mpsc::Receiver<String>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for c in l.incoming() {
                let mut s = c.unwrap();
                let (buf, n) = read_head(&mut s).unwrap().unwrap();
                let head = String::from_utf8_lossy(&buf[..n]).to_string();
                let len: usize = head
                    .lines()
                    .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap()))
                    .unwrap_or(0);
                let mut body = buf[n..].to_vec();
                let mut t = [0u8; 1024];
                while body.len() < len {
                    let k = s.read(&mut t).unwrap();
                    body.extend_from_slice(&t[..k]);
                }
                tx.send(format!("{}{}", head, String::from_utf8_lossy(&body))).unwrap();
                s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: keep-alive\r\n\r\n").unwrap();
                s.write_all(b"data: 1\n\n").unwrap();
                std::thread::sleep(Duration::from_millis(50));
                s.write_all(b"data: [DONE]\n\n").unwrap();
            }
        });
        (port, rx)
    }

    fn start(cfg: Config) -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        Proxy::new(cfg).spawn_listener(l).unwrap();
        port
    }

    fn send(port: u16, req: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }

    const KEY: &str = "test-key-0123456789";

    fn post(port: u16, auth: Option<&str>, extra: &str) -> String {
        let body = r#"{"prompt":"x","max_tokens":1,"stream":true}"#;
        let a = auth.map(|k| format!("Authorization: Bearer {}\r\n", k)).unwrap_or_default();
        send(
            port,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{}{}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                port, a, extra, body.len(), body
            ),
        )
    }

    #[test]
    fn key_required_and_never_forwarded() {
        let (up, rx) = fake_engine();
        let port = start(Config { upstream_port: up, key: Some(ApiKey::new(KEY).unwrap()), ..Config::default() });
        assert!(post(port, None, "").starts_with("HTTP/1.1 401"));
        assert!(post(port, Some("wrong-key-0123456789"), "").starts_with("HTTP/1.1 401"));
        let r = post(port, Some(KEY), "");
        assert!(r.starts_with("HTTP/1.1 200 OK"), "{}", r);
        assert!(r.contains("Connection: close") && !r.contains("keep-alive"), "{}", r);
        assert!(r.ends_with("data: 1\n\ndata: [DONE]\n\n"), "streamed body: {}", r);
        let seen = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(seen.starts_with("POST /v1/completions HTTP/1.1\r\n"), "{}", seen);
        assert!(!seen.to_ascii_lowercase().contains("authorization"), "key leaked upstream: {}", seen);
        assert!(!seen.contains(KEY));
        assert!(seen.contains("Connection: close") && seen.ends_with(r#""stream":true}"#), "{}", seen);
    }

    #[test]
    fn keyless_is_local_only() {
        let (up, _rx) = fake_engine();
        let port = start(Config { upstream_port: up, ..Config::default() });
        assert!(post(port, None, "").starts_with("HTTP/1.1 200"));
        assert!(post(port, None, "Origin: https://evil.example\r\n").starts_with("HTTP/1.1 403"));
        let r = send(port, "GET /v1/models HTTP/1.1\r\nHost: evil.example:8765\r\n\r\n");
        assert!(r.starts_with("HTTP/1.1 403"), "DNS rebinding guard: {}", r);
    }

    #[test]
    fn only_v1_and_sane_requests() {
        let (up, _rx) = fake_engine();
        let port = start(Config { upstream_port: up, ..Config::default() });
        assert!(send(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").starts_with("HTTP/1.1 404"));
        assert!(send(port, "GET /v1x HTTP/1.1\r\nHost: localhost\r\n\r\n").starts_with("HTTP/1.1 404"));
        let r = send(port, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
        assert!(r.starts_with("HTTP/1.1 411"), "{}", r);
        assert!(send(port, "garbage\r\n\r\n").starts_with("HTTP/1.1 400"));
        let small = start(Config { upstream_port: up, max_body: 4, ..Config::default() });
        assert!(post(small, None, "").starts_with("HTTP/1.1 413"));
    }

    #[test]
    fn engine_down_is_503() {
        let dead = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port(); // closed again
        let port = start(Config { upstream_port: dead, ..Config::default() });
        let r = post(port, None, "");
        assert!(r.starts_with("HTTP/1.1 503") && r.contains("engine not running"), "{}", r);
    }
}
