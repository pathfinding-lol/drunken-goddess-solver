//! Local HTTP server for the web UI and JSON API.
//!
//! Endpoints (see docs/API.md):
//! * GET  /              -> ui/index.html
//! * GET  /app.js        -> ui/app.js
//! * GET  /style.css     -> ui/style.css
//! * GET  /api/health    -> { ok, name, version }
//! * POST /api/solve     -> body: StateInput JSON; response: SolveOutput JSON (400 on error)
//! * GET  /api/live      -> LiveSnapshot JSON (optional ?pid=N)
//!
//! Standard library only: the UI files are embedded in the binary, every connection gets its own
//! thread, and solver panics are caught so the server stays up.

use crate::types::StateInput;
use crate::{api, live, SOLVER_NAME, SOLVER_VERSION};
use serde::Serialize;
use serde_json::json;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Duration;

const INDEX_HTML: &str = include_str!("../ui/index.html");
const APP_JS: &str = include_str!("../ui/app.js");
const STYLE_CSS: &str = include_str!("../ui/style.css");

const MAX_HEADER: usize = 64 * 1024;
const MAX_BODY: usize = 2 * 1024 * 1024;

/// Start the local server on 127.0.0.1:`port`. Blocks until the process is stopped.
pub fn run(port: u16) -> Result<(), String> {
    let listener = TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| format!("cannot bind 127.0.0.1:{port}: {e}"))?;
    println!("{} {} - local web UI", SOLVER_NAME, SOLVER_VERSION);
    println!("Open http://127.0.0.1:{port}/ in your browser. Press Ctrl+C to stop.");
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                std::thread::spawn(move || {
                    if let Err(e) = handle(stream) {
                        eprintln!("request error: {e}");
                    }
                });
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}

struct Request {
    method: String,
    path: String,
    query: String,
    body: Vec<u8>,
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn read_request(stream: &mut TcpStream) -> io::Result<Option<Request>> {
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(end) = find_header_end(&buf) {
            break end;
        }
        if buf.len() > MAX_HEADER {
            return Err(io::Error::new(ErrorKind::InvalidData, "headers too large"));
        }
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(io::Error::new(ErrorKind::UnexpectedEof, "incomplete request"));
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_ascii_uppercase();
    let target = parts.next().unwrap_or("/");
    if method.is_empty() || !target.starts_with('/') {
        return Err(io::Error::new(ErrorKind::InvalidData, "malformed request line"));
    }
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.to_string(), String::new()),
    };

    let mut content_length: usize = 0;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }
    if content_length > MAX_BODY {
        return Err(io::Error::new(ErrorKind::InvalidData, "body too large"));
    }

    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
        if body.len() > MAX_BODY + 4096 {
            break;
        }
    }
    body.truncate(content_length.min(MAX_BODY));

    Ok(Some(Request { method, path, query, body }))
}

fn respond(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn respond_json<T: Serialize>(stream: &mut TcpStream, status: u16, reason: &str, value: &T) {
    match serde_json::to_vec(value) {
        Ok(bytes) => {
            let _ = respond(stream, status, reason, "application/json; charset=utf-8", &bytes);
        }
        Err(e) => {
            let fallback = format!("{{\"ok\":false,\"error\":\"serialize error: {e}\"}}");
            let _ = respond(
                stream,
                500,
                "Internal Server Error",
                "application/json; charset=utf-8",
                fallback.as_bytes(),
            );
        }
    }
}

fn respond_error(stream: &mut TcpStream, status: u16, reason: &str, message: &str) {
    respond_json(stream, status, reason, &json!({ "ok": false, "error": message }));
}

fn query_u32(query: &str, key: &str) -> Option<u32> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                if let Ok(n) = v.trim().parse::<u32>() {
                    return Some(n);
                }
            }
        }
    }
    None
}

fn panic_text(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

fn handle(mut stream: TcpStream) -> io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

    let req = match read_request(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(e) => {
            let msg = format!("bad request: {e}");
            respond_error(&mut stream, 400, "Bad Request", &msg);
            return Ok(());
        }
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            respond(&mut stream, 200, "OK", "text/html; charset=utf-8", INDEX_HTML.as_bytes())
        }
        ("GET", "/app.js") => {
            respond(&mut stream, 200, "OK", "application/javascript; charset=utf-8", APP_JS.as_bytes())
        }
        ("GET", "/style.css") => {
            respond(&mut stream, 200, "OK", "text/css; charset=utf-8", STYLE_CSS.as_bytes())
        }
        ("GET", "/favicon.ico") => {
            respond(&mut stream, 204, "No Content", "image/x-icon", b"")
        }
        ("GET", "/api/health") => {
            let body = json!({
                "ok": true,
                "name": SOLVER_NAME,
                "version": SOLVER_VERSION,
            });
            respond_json(&mut stream, 200, "OK", &body);
            Ok(())
        }
        ("GET", "/api/live") => {
            let pid = query_u32(&req.query, "pid");
            let read = catch_unwind(AssertUnwindSafe(|| live::read_snapshot(pid)));
            match read {
                Ok(snapshot) => respond_json(&mut stream, 200, "OK", &snapshot),
                Err(payload) => {
                    let msg = panic_text(payload);
                    eprintln!("live reader panic: {msg}");
                    let body = json!({
                        "ok": false,
                        "attached": false,
                        "pid": pid,
                        "phase": null,
                        "state": null,
                        "notes": [format!("live reader panic: {msg}")],
                        "raw": {},
                    });
                    respond_json(&mut stream, 200, "OK", &body);
                }
            }
            Ok(())
        }
        ("POST", "/api/solve") => {
            let input: StateInput = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    respond_error(&mut stream, 400, "Bad Request", &format!("invalid state JSON: {e}"));
                    return Ok(());
                }
            };
            let solved = catch_unwind(AssertUnwindSafe(|| api::solve(&input)));
            match solved {
                Ok(Ok(out)) => respond_json(&mut stream, 200, "OK", &out),
                Ok(Err(msg)) => respond_error(&mut stream, 400, "Bad Request", &msg),
                Err(payload) => {
                    let msg = panic_text(payload);
                    eprintln!("solver panic: {msg}");
                    respond_error(&mut stream, 500, "Internal Server Error", &format!("solver panic: {msg}"));
                }
            }
            Ok(())
        }
        (_, "/api/solve") | (_, "/api/live") | (_, "/api/health") => {
            respond_error(&mut stream, 405, "Method Not Allowed", "method not allowed");
            Ok(())
        }
        _ => {
            respond_error(&mut stream, 404, "Not Found", "not found");
            Ok(())
        }
    }
}
