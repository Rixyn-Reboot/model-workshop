// Model Workshop - Tauri application entry (shared desktop + mobile).
//
// Stage 3 (Option B hybrid): this shell owns the Python engine lifecycle.
// The engine (ModelWorkshop/model_workshop.py) is NEVER modified. On startup
// the shell either reuses a live engine recorded by a previous run, or spawns
// a fresh one on a random localhost port (--port 0), parses its one-time
// startup token from stdout, and records {pid, origin, token} in a small file
// under %TEMP%. The frontend's bridge shim reads it via `engine_info` and
// routes /api/ fetches there; with no engine, probes fail exactly as in a
// plain browser and the UI falls back to its built-in DEMO MODE.
//
// Engine lifecycle (Stage 5): closing the app stops the engine by default -
// a graceful /api/quit request first, a force-kill fallback if it lingers -
// so nothing runs in the background unexpectedly. With the tray option on,
// closing the window only hides it (the engine keeps serving the phone) and
// the tray menu's Quit does the full stop. A live engine is reused on the
// next launch only while the app process that spawned it is still running;
// an orphaned engine (spawner hard-killed) is stopped and replaced, so a
// fresh launch never inherits a stale engine or session.
//  * Both engine pipes (stdout/stderr) are drained continuously so the
//    engine can never block on a full pipe during long jobs.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::os::windows::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{Manager, State};

#[derive(Clone, serde::Serialize)]
pub struct EngineInfo {
    pub status: String, // "starting" | "ready" | "failed"
    pub origin: Option<String>,
    pub token: Option<String>,
    /// LAN URL for phone/tablet remotes; present only while the engine runs with --lan.
    pub lan_url: Option<String>,
    /// The user's phone-access preference (drives the UI toggle).
    pub lan_enabled: bool,
}

pub struct AppState {
    engine: Mutex<EngineInfo>,
    child: Mutex<Option<Child>>,
}

impl AppState {
    fn starting() -> Self {
        Self {
            engine: Mutex::new(EngineInfo {
                status: "starting".into(),
                origin: None,
                token: None,
                lan_url: None,
                lan_enabled: lan_config_enabled(),
            }),
            child: Mutex::new(None),
        }
    }
}

#[tauri::command]
fn engine_info(state: State<AppState>) -> EngineInfo {
    state.engine.lock().unwrap().clone()
}

/// App version (from Cargo.toml), shown in the About dialog.
#[tauri::command]
fn app_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Result of a proxied engine request (returned to the frontend shim).
#[derive(Clone, serde::Serialize)]
pub struct FetchResult {
    pub status: u16,
    pub ok: bool,
    pub body: String,
}

/// Proxy a JSON API call to the engine from Rust. WebView2 blocks the page's
/// cross-origin fetches to http://127.0.0.1 (the engine sends no CORS headers,
/// and we must not modify the engine), so the shim routes /api/ calls through
/// this command instead. Rust performs the raw HTTP request itself - no CORS.
#[tauri::command]
async fn engine_fetch(state: State<'_, AppState>, method: String, path: String, body: Option<String>) -> Result<FetchResult, String> {
    let (origin, token) = {
        let info = state.engine.lock().unwrap().clone();
        match (info.origin, info.token) {
            (Some(o), Some(t)) if info.status == "ready" => (o, t),
            _ => {
                append_log(&format!("[diag] engine_fetch {method} {path} -> engine not ready"));
                return Err("engine not ready".into());
            }
        }
    };
    let (m, p) = (method, path);
    let (log_m, log_p) = (m.clone(), p.clone());
    let out = tauri::async_runtime::spawn_blocking(move || do_fetch(&origin, &token, &m, &p, body))
        .await
        .map_err(|e| {
            append_log(&format!("[diag] engine_fetch {log_m} {log_p} -> task error: {e}"));
            format!("task: {e}")
        })?;
    match &out {
        Ok(r) => append_log(&format!("[diag] engine_fetch {log_m} {log_p} -> {}", r.status)),
        Err(e) => append_log(&format!("[diag] engine_fetch {log_m} {log_p} -> error: {e}")),
    }
    out
}

/// Turn phone access (LAN exposure) on or off. Refuses to interrupt a running
/// compression, then restarts the engine so it binds to localhost only, or to
/// the whole local network when enabled.
#[tauri::command]
async fn set_lan(app: tauri::AppHandle, enabled: bool) -> Result<(), String> {
    write_lan_config(enabled);

    // Never restart while a compression is running.
    let pending = {
        let info = app.state::<AppState>().engine.lock().unwrap().clone();
        match (info.status.as_str(), info.origin, info.token) {
            ("ready", Some(o), Some(t)) => Some((o, t)),
            _ => None,
        }
    };
    if let Some((o, t)) = pending {
        let busy = tauri::async_runtime::spawn_blocking(move || engine_is_busy(&o, &t))
            .await
            .map_err(|e| format!("task: {e}"))?;
        if busy {
            return Err("A compression is still running - let it finish before switching phone access.".into());
        }
    }

    // Mark restarting, stop the old engine, and start a new one.
    *app.state::<AppState>().engine.lock().unwrap() = EngineInfo {
        status: "starting".into(),
        origin: None,
        token: None,
        lan_url: None,
        lan_enabled: enabled,
    };
    kill_engine(&app);
    spawn_new_engine(app, enabled);
    Ok(())
}

/// Minimal HTTP/1.1 request over a raw TCP stream. The engine frames every
/// response with Content-Length (never chunked), so reading to end-of-stream
/// and splitting on the header/body separator is safe.
fn do_fetch(origin: &str, token: &str, method: &str, path: &str, body: Option<String>) -> Result<FetchResult, String> {
    let port: u16 = origin.rsplit(':').next().and_then(|p| p.parse().ok()).ok_or_else(|| "bad origin".to_string())?;
    let mut stream = TcpStream::connect(("127.0.0.1", port)).map_err(|e| format!("connect: {e}"))?;
    // The native file/folder dialog (POST /api/pick) blocks the engine until the
    // user answers it, so it gets a 10-minute leash - a slow picker must never
    // trip the proxy timeout and let the in-page browser replace the OS dialog.
    let read_secs = if path.starts_with("/api/pick") { 600 } else { 120 };
    stream.set_read_timeout(Some(Duration::from_secs(read_secs))).ok();
    let body_str = body.unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-Token: {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_str}",
        body_str.len()
    );
    stream.write_all(req.as_bytes()).map_err(|e| format!("write: {e}"))?;
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).map_err(|e| format!("read: {e}"))?;
    let text = String::from_utf8_lossy(&buf);
    let (head, body_part) = match text.find("\r\n\r\n") {
        Some(i) => (&text[..i], &text[i + 4..]),
        None => (&text[..], ""),
    };
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    Ok(FetchResult { status, ok: (200..300).contains(&status), body: body_part.to_string() })
}

fn pid_file_path() -> String {
    let temp = std::env::var("TEMP").unwrap_or_else(|_| ".".to_string());
    std::path::Path::new(&temp)
        .join("mwtauri-engine.json")
        .to_string_lossy()
        .into_owned()
}

#[derive(serde::Deserialize, serde::Serialize)]
struct EngineRecord {
    pid: u32,
    origin: String,
    token: String,
    /// Present when the recorded engine was started with --lan.
    #[serde(default)]
    lan_url: Option<String>,
    /// PID of the app process that spawned this engine. An engine is only
    /// reusable while that process is still alive, so an app that was
    /// hard-killed can never leave its engine behind for the next launch to
    /// inherit (which would hand over a stale session). Old records without
    /// this field count as dead and get cleaned up.
    #[serde(default)]
    app_pid: u32,
}

/// True if the given process id still exists (handles pid reuse gracefully:
/// we only need "is some process alive with this id" right after launch).
fn pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(access: u32, inherit_handle: i32, pid: u32) -> *mut std::ffi::c_void;
        fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
    }
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return false;
        }
        CloseHandle(h);
        true
    }
}

fn read_record(path: &str) -> Option<EngineRecord> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
}

fn write_record(path: &str, rec: &EngineRecord) {
    if let Ok(s) = serde_json::to_string(rec) {
        let _ = std::fs::write(path, s);
    }
}

/// Append a line to %TEMP%\mwtauri-engine.log so engine startup problems
/// (e.g. the folder singleton refusing a second instance) are diagnosable
/// even when the app runs detached with no console.
fn append_log(line: &str) {
    let temp = std::env::var("TEMP").unwrap_or_else(|_| ".".to_string());
    let p = std::path::Path::new(&temp).join("mwtauri-engine.log");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
        let _ = writeln!(f, "{line}");
    }
}

/// GET /api/info with the token; true only on HTTP 200 with a JSON body.
fn probe_engine(origin: &str, token: &str) -> bool {
    let port: u16 = match origin
        .rsplit(':')
        .next()
        .and_then(|p| p.parse().ok())
    {
        Some(p) => p,
        None => return false,
    };
    let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(4)));
    let req = format!(
        "GET /api/info HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-Token: {token}\r\nConnection: close\r\n\r\n"
    );
    if s.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = Vec::new();
    if s.read_to_end(&mut buf).is_err() {
        return false;
    }
    let text = String::from_utf8_lossy(&buf);
    text.lines().next().map_or(false, |l| l.contains(" 200 ")) && text.contains('{')
}

/// Extract (origin, token) from the engine's startup line
/// "http://127.0.0.1:PORT/?t=TOKEN" (possibly followed by more text).
fn parse_token_url(line: &str) -> Option<(String, String)> {
    let idx = line.find("http://127.0.0.1:")?;
    let after = line[idx..].strip_prefix("http://127.0.0.1:")?;
    let slash = after.find('/')?;
    let port = &after[..slash];
    let rest = &after[slash..];
    let tpos = rest.find("?t=")? + 3;
    let token = &rest[tpos..];
    let end = token.find(char::is_whitespace).unwrap_or(token.len());
    let token = token.get(..end)?;
    if port.is_empty() || token.is_empty() {
        return None;
    }
    Some((
        format!("http://127.0.0.1:{port}"),
        token.to_string(),
    ))
}

/// The user's phone-access (LAN) preference, persisted across launches.
fn lan_config_path() -> String {
    let base = std::env::var("APPDATA")
        .or_else(|_| std::env::var("TEMP"))
        .unwrap_or_else(|_| ".".to_string());
    std::path::Path::new(&base)
        .join("mwtauri-lan.json")
        .to_string_lossy()
        .into_owned()
}

fn lan_config_enabled() -> bool {
    std::fs::read_to_string(lan_config_path())
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("enabled").and_then(|e| e.as_bool()))
        .unwrap_or(false)
}

fn write_lan_config(enabled: bool) {
    let _ = std::fs::write(lan_config_path(), format!(r#"{{"enabled":{}}}"#, enabled));
}

/// The user's tray preference, persisted across launches (%APPDATA%\mwtauri-tray.json).
fn tray_config_path() -> String {
    let base = std::env::var("APPDATA")
        .or_else(|_| std::env::var("TEMP"))
        .unwrap_or_else(|_| ".".to_string());
    std::path::Path::new(&base)
        .join("mwtauri-tray.json")
        .to_string_lossy()
        .into_owned()
}

fn tray_config_enabled() -> bool {
    std::fs::read_to_string(tray_config_path())
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("enabled").and_then(|e| e.as_bool()))
        .unwrap_or(false)
}

fn write_tray_config(enabled: bool) {
    let _ = std::fs::write(tray_config_path(), format!(r#"{{"enabled":{}}}"#, enabled));
}

#[tauri::command]
fn tray_info() -> bool {
    tray_config_enabled()
}

/// Persist the tray preference. With this on, closing the window only hides the
/// app to the system tray; the engine (and phone access) keeps running.
#[tauri::command]
fn set_tray(enabled: bool) {
    write_tray_config(enabled);
}

/// Default folder for shrunk models: an "Outputs" subfolder right next to the
/// app's executable (i.e. inside the Model Workshop folder). Created on demand;
/// the frontend falls back to this when the user hasn't picked a different save
/// location.
#[tauri::command]
fn output_dir() -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let base = exe.parent().ok_or_else(|| "cannot resolve app folder".to_string())?;
    let dir = base.join("Outputs");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    Ok(dir.to_string_lossy().into_owned())
}

/// Extract the LAN URL (http://<ip>:port/?t=token where the host is not
/// 127.0.0.1/localhost) from a startup output line.
fn parse_lan_url(line: &str) -> Option<String> {
    let idx = line.find("http://")?;
    let rest = &line[idx..];
    if rest.starts_with("http://127.0.0.1:") || rest.starts_with("http://localhost:") {
        return None;
    }
    if !rest.contains("?t=") {
        return None;
    }
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    let url = rest.get(..end)?;
    Some(url.to_string())
}

/// True while the engine reports a job in the "working" state, so the shell
/// can refuse to restart it mid-compression.
fn engine_is_busy(origin: &str, token: &str) -> bool {
    let port: u16 = match origin.rsplit(':').next().and_then(|p| p.parse().ok()) {
        Some(p) => p,
        None => return false,
    };
    let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(3)));
    let req = format!(
        "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-Token: {token}\r\nConnection: close\r\n\r\n"
    );
    if s.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = Vec::new();
    if s.read_to_end(&mut buf).is_err() {
        return false;
    }
    let text = String::from_utf8_lossy(&buf);
    let body = match text.find("\r\n\r\n") {
        Some(i) => &text[i + 4..],
        None => return false,
    };
    match serde_json::from_str::<serde_json::Value>(body) {
        Ok(v) => v.get("state").and_then(|s| s.as_str()) == Some("working"),
        Err(_) => false,
    }
}

fn set_failed(app: &tauri::AppHandle, msg: &str) {
    eprintln!("engine: {msg} - UI will stay in demo mode");
    *app.state::<AppState>().engine.lock().unwrap() = EngineInfo {
        status: "failed".into(),
        origin: None,
        token: None,
        lan_url: None,
        lan_enabled: lan_config_enabled(),
    };
}

/// Kill the running engine. Prefers the child handle this process owns; falls
/// back to the recorded pid for a reused engine, but only after re-probing that
/// it really is the engine (guards against pid reuse).
fn kill_engine(app: &tauri::AppHandle) {
    if let Some(mut child) = app.state::<AppState>().child.lock().unwrap().take() {
        let _ = child.kill();
        let _ = child.wait();
        return;
    }
    if let Some(rec) = read_record(&pid_file_path()) {
        if probe_engine(&rec.origin, &rec.token) {
            let pid_str = rec.pid.to_string();
            let mut tk = Command::new("taskkill");
            tk.args(["/PID", &pid_str, "/F"]);
            // taskkill is a console app too: hide its flash of a window.
            tk.creation_flags(0x0800_0000);
            let _ = tk.status();
        }
    }
}

/// Stop the engine for good: ask it to quit through its own API (graceful),
/// give the process a moment to exit, then force-kill as a fallback. Called
/// when the app exits with tray mode off, and from the tray menu's Quit.
fn stop_engine(app: &tauri::AppHandle) {
    let info = app.state::<AppState>().engine.lock().unwrap().clone();
    if let (Some(o), Some(t)) = (&info.origin, &info.token) {
        let _ = do_fetch(&o, &t, "POST", "/api/quit", None);
    }
    // If we own the process, wait briefly for it to exit on its own.
    for _ in 0..20 {
        let exited = {
            let st = app.state::<AppState>();
            let r = match st.child.lock().unwrap().as_mut() {
                Some(c) => matches!(c.try_wait(), Ok(Some(_))),
                None => true,
            };
            r
        };
        if exited {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    kill_engine(app);
}

/// Start a fresh engine, optionally LAN-exposed. Parses the startup token (and
/// the LAN URL when --lan is on) from stdout and records the engine so the next
/// launch can reuse it.
fn spawn_new_engine(app: tauri::AppHandle, lan: bool) {
    // Self-contained release: prefer the bundled runtime (runtime\model_workshop.exe
    // next to the app exe, carrying its own Python + torch). Fall back to the dev /
    // system-Python path when no bundle is present, so source checkouts keep working.
    let bundled = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("runtime").join("model_workshop.exe")))
        .filter(|p| p.exists());

    let mut cmd = match bundled {
        Some(bundle) => {
            let rundir = bundle
                .parent()
                .unwrap_or(std::path::Path::new("."))
                .to_path_buf();
            let mut c = Command::new(bundle);
            c.arg("--port")
                .arg("0")
                .arg("--no-browser");
            if lan {
                c.arg("--lan");
            }
            c.current_dir(rundir);
            c
        }
        None => {
            let dir = std::env::var("MW_ENGINE_DIR").unwrap_or_else(|_| {
                r"C:\AI-MODEL-STORAGE\AI Workspaces\Model Workshop\ModelWorkshop".to_string()
            });
            let py = std::env::var("MW_PYTHON").unwrap_or_else(|_| "python".to_string());
            let mut c = Command::new(&py);
            c.arg("model_workshop.py")
                .arg("--port")
                .arg("0")
                .arg("--no-browser");
            if lan {
                c.arg("--lan");
            }
            c.current_dir(&dir);
            c
        }
    };
    // The engine is a console-subsystem exe and both its pipes are captured
    // here, so a visible console would sit empty for the whole session (the
    // "black box"). CREATE_NO_WINDOW keeps the child windowless.
    cmd.creation_flags(0x0800_0000);
    let child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();

    let mut child = match child {
        Ok(c) => c,
        Err(e) => {
            set_failed(&app, &format!("spawn failed ({e})"));
            return;
        }
    };

    // Drain stderr so the engine can never block on a full pipe.
    if let Some(stderr) = child.stderr.take() {
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().flatten() {
                eprintln!("[engine] {line}");
                append_log(&line);
            }
        });
    }
    let stdout = match child.stdout.take() {
        Some(s) => s,
        None => {
            set_failed(&app, "no stdout pipe");
            return;
        }
    };
    let pid = child.id();
    *app.state::<AppState>().child.lock().unwrap() = Some(child);

    let app2 = app.clone();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let mut origin_seen = false;
        let mut lan_seen = false;
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break, // engine exited
                Ok(_) => {
                    if !origin_seen {
                        if let Some((origin, token)) = parse_token_url(&line) {
                            eprintln!("engine: ready at {origin}");
                            *app2.state::<AppState>().engine.lock().unwrap() = EngineInfo {
                                status: "ready".into(),
                                origin: Some(origin.clone()),
                                token: Some(token.clone()),
                                lan_url: None,
                                lan_enabled: lan,
                            };
                            write_record(
                                &pid_file_path(),
                                &EngineRecord { pid, origin, token, lan_url: None, app_pid: std::process::id() },
                            );
                            origin_seen = true;
                        }
                    }
                    // The LAN URL is printed a few lines after the localhost one.
                    if origin_seen && !lan_seen && lan {
                        if let Some(lan_url) = parse_lan_url(&line) {
                            {
                                let st = app2.state::<AppState>();
                                let mut g = st.engine.lock().unwrap();
                                g.lan_url = Some(lan_url.clone());
                            }
                            if let Some(mut rec) = read_record(&pid_file_path()) {
                                rec.lan_url = Some(lan_url);
                                write_record(&pid_file_path(), &rec);
                            }
                            lan_seen = true;
                            eprintln!("engine: LAN url captured for phone access");
                        }
                    }
                }
                Err(_) => break,
            }
        }
        if !origin_seen {
            let st = app2.state::<AppState>();
            let mut g = st.engine.lock().unwrap();
            if g.status == "starting" {
                g.status = "failed".into();
            }
        }
    });
}

/// Startup entry: reuse a live engine when possible, otherwise spawn a fresh
/// one matching the persisted phone-access (LAN) preference.
fn spawn_engine(app: tauri::AppHandle) {
    let want_lan = lan_config_enabled();

    // Reuse a live engine only when the app process that spawned it is still
    // running (and its LAN state matches the preference). An engine whose
    // spawner was hard-killed is an orphan: stop it and start a fresh one, so
    // a new launch can never inherit a stale engine or its session.
    if let Some(rec) = read_record(&pid_file_path()) {
        if probe_engine(&rec.origin, &rec.token) {
            if !pid_alive(rec.app_pid) {
                eprintln!("engine: orphaned instance at {} (spawner pid {} gone) - stopping it", rec.origin, rec.app_pid);
                kill_engine(&app);
            } else if rec.lan_url.is_some() == want_lan {
                eprintln!("engine: reusing existing instance at {}", rec.origin);
                *app.state::<AppState>().engine.lock().unwrap() = EngineInfo {
                    status: "ready".into(),
                    origin: Some(rec.origin),
                    token: Some(rec.token),
                    lan_url: rec.lan_url,
                    lan_enabled: want_lan,
                };
                return;
            } else {
                eprintln!("engine: LAN preference changed - restarting to match");
                kill_engine(&app);
            }
        }
    }
    spawn_new_engine(app, want_lan);
}


#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(AppState::starting())
        .invoke_handler(tauri::generate_handler![engine_info, app_version, engine_fetch, set_lan, tray_info, set_tray, output_dir])
        .on_window_event(|window, event| {
            // Closing the window: hide to the tray when the user asked for that,
            // otherwise stop the engine so nothing lingers in the background.
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if tray_config_enabled() {
                    api.prevent_close();
                    let _ = window.hide();
                } else {
                    let handle = window.app_handle().clone();
                    stop_engine(&handle);
                }
            }
        })
        .setup(|app| {
            let handle = app.handle().clone();
            std::thread::spawn(move || spawn_engine(handle));

            // System tray (Stage 5): Open brings the window back, Quit stops the
            // engine and exits. The icon is the app's 32x32 ribbon emblem.
            let open_item = tauri::menu::MenuItemBuilder::with_id("open", "Open Model Workshop").build(app)?;
            let quit_item = tauri::menu::MenuItemBuilder::with_id("quit", "Quit").build(app)?;
            let menu = tauri::menu::MenuBuilder::new(app)
                .item(&open_item)
                .item(&quit_item)
                .build()?;
            tauri::tray::TrayIconBuilder::new()
                .icon(tauri::image::Image::from_bytes(include_bytes!("../icons/32x32.png"))?)
                .tooltip("Model Workshop")
                .menu(&menu)
                .on_menu_event(|app, event| match event.id().as_ref() {
                    "open" => {
                        if let Some(w) = app.get_webview_window("main") {
                            let _ = w.unminimize();
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
                    }
                    "quit" => {
                        let h = app.clone();
                        stop_engine(&h);
                        h.exit(0);
                    }
                    _ => {}
                })
                .build(app)?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}