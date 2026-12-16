//! A tiny blocking HTTP/1.1 client for the launcher's `/health` and smoke requests to the engine on the
//! loopback interface. One request per connection (`Connection: close`), read to EOF, chunked bodies decoded.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

/// Upper bound for a response the launcher reads (health / 4-token smoke answers are tiny).
const MAX_RESPONSE: usize = 4 << 20;

/// `METHOD path` to `127.0.0.1:port` -> (status, body).
pub fn request(port: u16, method: &str, path: &str, body: Option<&[u8]>, timeout: Duration)
               -> Result<(u16, Vec<u8>), String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut s = TcpStream::connect_timeout(&addr, timeout.min(Duration::from_secs(5))).map_err(|e| e.to_string())?;
    s.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    s.set_write_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    let mut head = format!(
        "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\nAccept: application/json\r\n",
        method, path, port
    );
    if let Some(b) = body {
        head.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", b.len()));
    }
    head.push_str("\r\n");
    s.write_all(head.as_bytes()).map_err(|e| e.to_string())?;
    if let Some(b) = body {
        s.write_all(b).map_err(|e| e.to_string())?;
    }
    let mut buf = Vec::new();
    s.take(MAX_RESPONSE as u64 + 1).read_to_end(&mut buf).map_err(|e| e.to_string())?;
    if buf.len() > MAX_RESPONSE {
        return Err("response too large".into());
    }
    parse_response(&buf)
}

pub fn get(port: u16, path: &str, timeout: Duration) -> Result<(u16, Vec<u8>), String> {
    request(port, "GET", path, None, timeout)
}

pub fn post_json(port: u16, path: &str, body: &serde_json::Value, timeout: Duration)
                 -> Result<(u16, Vec<u8>), String> {
    let b = serde_json::to_vec(body).map_err(|e| e.to_string())?;
    request(port, "POST", path, Some(&b), timeout)
}

/// Parse a complete response (head + body up to EOF).
pub fn parse_response(buf: &[u8]) -> Result<(u16, Vec<u8>), String> {
    let mut headers = [httparse::EMPTY_HEADER; 64];
    let mut r = httparse::Response::new(&mut headers);
    let n = match r.parse(buf).map_err(|e| format!("bad response: {}", e))? {
        httparse::Status::Complete(n) => n,
        httparse::Status::Partial => return Err("incomplete response".into()),
    };
    let code = r.code.unwrap_or(0);
    let mut chunked = false;
    let mut length = None;
    for h in r.headers.iter() {
        if h.name.eq_ignore_ascii_case("transfer-encoding") {
            chunked = String::from_utf8_lossy(h.value).to_ascii_lowercase().contains("chunked");
        } else if h.name.eq_ignore_ascii_case("content-length") {
            length = std::str::from_utf8(h.value).ok().and_then(|v| v.trim().parse::<usize>().ok());
        }
    }
    let rest = &buf[n..];
    let body = if chunked {
        dechunk(rest)?
    } else if let Some(l) = length {
        rest[..l.min(rest.len())].to_vec()
    } else {
        rest.to_vec()
    };
    Ok((code, body))
}

/// Decode a chunked body (trailers ignored).
pub fn dechunk(mut b: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let eol = b.windows(2).position(|w| w == b"\r\n").ok_or("bad chunk")?;
        let line = std::str::from_utf8(&b[..eol]).map_err(|_| "bad chunk")?;
        let size = usize::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16).map_err(|_| "bad chunk")?;
        b = &b[eol + 2..];
        if size == 0 {
            return Ok(out);
        }
        if b.len() < size + 2 {
            return Err("truncated chunk".into());
        }
        out.extend_from_slice(&b[..size]);
        b = &b[size + 2..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plain_and_chunked() {
        let (c, b) = parse_response(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nhiXX").unwrap();
        assert_eq!((c, b.as_slice()), (200, &b"hi"[..]));
        let (c, b) =
            parse_response(b"HTTP/1.1 500 X\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2;x=y\r\nde\r\n0\r\n\r\n")
                .unwrap();
        assert_eq!((c, b.as_slice()), (500, &b"abcde"[..]));
        let (c, b) = parse_response(b"HTTP/1.0 200 OK\r\n\r\n{}").unwrap();
        assert_eq!((c, b.as_slice()), (200, &b"{}"[..]));
    }
}
