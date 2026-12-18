//! Native shell: a window for the web UI, native file drag-out (the drag plugin),
//! and starting/stopping the Python search backend.
//!
//! Two ways to find the backend:
//! - built from a checkout (`npm run app`): the checkout's `backend/.venv`, as set up with `uv sync`;
//! - the downloadable build (`sh dist.sh`): the backend's source and the `uv` program are inside the app.
//!   On first launch `uv` downloads Python and the backend's packages into the app's support folder
//!   (`~/Library/Application Support/SFX Librarian` on macOS, `%LOCALAPPDATA%\io.github.maxfairwinds.sfx-librarian` on Windows,
//!   `~/.local/share/SFX Librarian` on Linux), where the index and chats are kept too.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use tauri::{AppHandle, Manager, RunEvent};
use tauri_plugin_updater::UpdaterExt;

/// The backend's port. SFX_PORT moves it, as it does for the backend itself (the window's UI still
/// expects 47810, so that is for testing the shell only).
fn port() -> u16 {
    std::env::var("SFX_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(47810)
}
/// True in the downloadable build (dist.sh compiles with `--cfg sfx_dist`).
const DIST: bool = cfg!(sfx_dist);
/// This app's version. The backend it starts is told, and says so when asked (/whoami).
const VERSION: &str = env!("CARGO_PKG_VERSION");
/// When the app was opened: the backend counts its start-up from here, so its log shows the whole wait.
static OPENED: std::sync::OnceLock<std::time::SystemTime> = std::sync::OnceLock::new();
/// Written in place of a version in the setup stamp: check the environment at the next start.
const RECHECK: &str = "recheck";
/// The checkout this app was built from. Left out of the downloadable build, which never uses it.
#[cfg(not(sfx_dist))]
const CHECKOUT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../backend");
#[cfg(sfx_dist)]
const CHECKOUT: &str = "";

#[derive(Default)]
struct Backend {
    /// The program this app started and stops on quit: the first-launch install, then the backend.
    child: Mutex<Option<Child>>,
    /// What the UI shows while it waits: "" (nothing to report), "installing" (first-time setup),
    /// "updating" (packages after an app update), "checking" (the packages, on an ordinary start),
    /// "starting", or "failed: <what to do>".
    setup: Mutex<String>,
    /// The setup's log, once it is known where that is: its latest line is shown under the message.
    log: Mutex<Option<PathBuf>>,
    quitting: AtomicBool,
}

impl Backend {
    fn say(&self, text: &str) {
        *self.setup.lock().unwrap() = text.to_string();
    }
}

/// What the window shows while the backend is not answering yet.
#[tauri::command]
fn setup_state(state: tauri::State<Backend>) -> String {
    state.setup.lock().unwrap().clone()
}

/// What the setup, and then the starting backend, is doing right now: the latest line of its log
/// ("Downloading torch (120.9MiB)", "Opening the library index").
#[tauri::command]
fn setup_detail(state: tauri::State<Backend>) -> String {
    let Some(path) = state.log.lock().unwrap().clone() else { return String::new() };
    let text = fs::read_to_string(path).unwrap_or_default();
    text.lines().rev().map(str::trim).find(|line| !line.is_empty()).unwrap_or("").chars().take(160).collect()
}

/// The newer version on the Releases page, if there is one. Only the downloadable build updates itself:
/// a build from a checkout is updated with git.
#[tauri::command]
async fn update_check(app: AppHandle) -> Result<Option<String>, String> {
    if !can_update() {
        return Ok(None);
    }
    let updater = app.updater().map_err(|e| e.to_string())?;
    let update = updater.check().await.map_err(|e| e.to_string())?;
    Ok(update.map(|u| u.version))
}

/// Download the newer version, check its signature, put it in place of this app and reopen. The index,
/// chats and Python environment live in the app's support folder and are not touched; the new version brings
/// its Python packages in line when it starts.
#[tauri::command]
async fn update_install(app: AppHandle) -> Result<(), String> {
    if !DIST {
        return Err("This build was made from a checkout; update it with git.".into());
    }
    let updater = app.updater().map_err(|e| e.to_string())?;
    let Some(update) = updater.check().await.map_err(|e| e.to_string())? else {
        return Err("This is already the newest version.".into());
    };
    // On Windows the installer ends this program on the spot, with no ordinary quit: the backend is stopped
    // here first, or it would outlive the app and the new version would find the old one still answering.
    #[cfg(windows)]
    {
        let bytes = update.download(|_, _| {}, || {}).await.map_err(|e| e.to_string())?;
        let state = app.state::<Backend>();
        state.quitting.store(true, Ordering::SeqCst);
        let child = state.child.lock().unwrap().take();
        if let Some(mut child) = child {
            stop(&mut child);
        }
        update.install(bytes).map_err(|e| e.to_string())?;
    }
    #[cfg(not(windows))]
    update.download_and_install(|_, _| {}, || {}).await.map_err(|e| e.to_string())?;
    // An AppImage is reopened by hand: started again from inside the running one, it would inherit the old
    // one's library paths, which no longer exist once this app has quit. The short wait lets the backend stop.
    #[cfg(target_os = "linux")]
    if let Some(appimage) = std::env::var_os("APPIMAGE") {
        let mut again = background(Path::new("sh"));
        again.args(["-c", "sleep 2; exec \"$0\""]).arg(appimage);
        again.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        again.spawn().map_err(|e| format!("The update is installed, but the app could not reopen itself: {e}"))?;
        app.exit(0);
        return Ok(());
    }
    app.restart() // quits the usual way first, which stops the backend
}

/// Show a file in Explorer. On Windows the window does it itself: Explorer opened by the backend, a
/// program with no window of its own, comes up behind the app.
#[tauri::command]
fn reveal(path: String) -> Result<(), String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        Command::new("explorer").raw_arg(format!("/select,\"{path}\"")).spawn().map_err(|e| e.to_string())?;
    }
    let _ = path;
    Ok(())
}

/// Only the downloadable build updates itself, and on Linux only the AppImage: a .deb belongs to the
/// system's package manager, which this app cannot write over.
fn can_update() -> bool {
    DIST && (!cfg!(target_os = "linux") || std::env::var_os("APPIMAGE").is_some())
}

/// Windows hands out the app's folder in a long form (`\\?\C:\...`) that some programs do not take.
fn plain(path: PathBuf) -> PathBuf {
    match path.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(rest) if cfg!(windows) && !rest.starts_with("UNC\\") => PathBuf::from(rest),
        _ => path,
    }
}

fn backend_running() -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port()));
    TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok()
}

/// Who this app runs as, spelled the way the backend's /whoami spells it (`desktop.user` there).
fn me() -> Option<String> {
    if cfg!(windows) {
        let part = |name: &str| std::env::var(name).unwrap_or_default();
        return Some(format!("{}\\{}", part("USERDOMAIN"), part("USERNAME")).to_lowercase());
    }
    let out = Command::new("id").arg("-u").output().ok()?;
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// What the backend already answering on the port says about itself (/whoami): the user it runs as, its
/// process, and the version of the app that started it. Older backends leave out the last two.
#[derive(Default)]
struct Answering {
    user: String,
    pid: Option<u32>,
    app: String,
}

fn who_answers() -> Option<Answering> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port()));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    stream.write_all(b"GET /whoami HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").ok()?;
    let mut reply = String::new();
    stream.read_to_string(&mut reply).ok()?;
    let body: serde_json::Value = serde_json::from_str(reply.split("\r\n\r\n").nth(1)?).ok()?;
    let text = |name: &str| body.get(name).and_then(|v| v.as_str()).unwrap_or("").to_string();
    Some(Answering {
        user: text("user"),
        pid: body.get("pid").and_then(|v| v.as_u64()).and_then(|n| u32::try_from(n).ok()),
        app: text("app"),
    })
}

/// The process listening on the backend's port, for a backend too old to say, or too stuck to answer.
fn listener() -> Option<u32> {
    let out = if cfg!(windows) {
        let ask = format!("(Get-NetTCPConnection -LocalPort {} -State Listen).OwningProcess", port());
        background(Path::new("powershell")).args(["-NoProfile", "-Command", &ask]).output().ok()?
    } else {
        Command::new("lsof").args(["-nP", "-t", &format!("-iTCP:{}", port()), "-sTCP:LISTEN"]).output().ok()?
    };
    String::from_utf8_lossy(&out.stdout).split_whitespace().next()?.parse().ok()
}

/// Stop a backend this app did not start: one left running by an earlier version of the app, which an
/// update on Windows ends without its ordinary quit. True once the port is free. Another user's backend
/// cannot be stopped from here and stays.
fn stop_leftover(pid: Option<u32>) -> bool {
    let Some(pid) = pid.or_else(listener) else { return false };
    if cfg!(windows) {
        let _ = background(Path::new("taskkill")).args(["/PID", &pid.to_string(), "/T", "/F"]).output();
    } else {
        let _ = Command::new("kill").arg(pid.to_string()).output();
    }
    for _ in 0..40 {
        if !backend_running() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    false
}

/// Folder holding the Python backend of a checkout. Defaults to the checkout this app was
/// built from; set SFX_BACKEND_DIR to point somewhere else.
fn checkout_dir() -> PathBuf {
    std::env::var_os("SFX_BACKEND_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(CHECKOUT))
}

/// A program run in the background. On Windows it gets no console window of its own.
fn background(program: &Path) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    // An AppImage starts the app with its own folder put into many settings (library and Python paths
    // among them), which is right for the app and wrong for anything else: Python then looks for its own
    // files inside the AppImage. Programs this app starts get those settings without the AppImage's entries.
    #[cfg(target_os = "linux")]
    if let Some(appdir) = std::env::var("APPDIR").ok().filter(|d| !d.is_empty()) {
        for (name, value) in std::env::vars() {
            if !value.contains(&appdir) {
                continue;
            }
            let rest: Vec<&str> = value.split(':').filter(|part| !part.contains(&appdir)).collect();
            if rest.iter().all(|part| part.is_empty()) {
                cmd.env_remove(&name);
            } else {
                cmd.env(&name, rest.join(":"));
            }
        }
        cmd.env_remove("PYTHONDONTWRITEBYTECODE");
    }
    cmd
}

/// Where a Python environment keeps its interpreter.
fn python_in(venv: &Path) -> PathBuf {
    if cfg!(windows) { venv.join("Scripts").join("python.exe") } else { venv.join("bin").join("python") }
}

/// Stop a program this app started, and on Windows what it started in turn: there the environment's
/// python.exe can be a small launcher with the real interpreter running under it.
fn stop(child: &mut Child) {
    #[cfg(windows)]
    {
        let _ = background(Path::new("taskkill")).args(["/PID", &child.id().to_string(), "/T", "/F"]).output();
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn serve(python: &Path, dir: &Path) -> Command {
    let mut cmd = background(python);
    cmd.args(["-m", "sfx.cli", "serve", "--quiet"]).current_dir(dir).stdin(Stdio::null());
    cmd
}

/// Hand the child to the app so quitting stops it. Returns false when the app is already quitting.
fn keep(state: &Backend, mut child: Child) -> bool {
    let mut slot = state.child.lock().unwrap();
    if state.quitting.load(Ordering::SeqCst) {
        stop(&mut child);
        return false;
    }
    *slot = Some(child);
    true
}

/// Wait for the kept child to finish. None when quitting took it away first.
fn wait_kept(state: &Backend) -> Option<bool> {
    loop {
        {
            let mut slot = state.child.lock().unwrap();
            match slot.as_mut() {
                None => return None,
                Some(child) => {
                    if let Ok(Some(status)) = child.try_wait() {
                        *slot = None;
                        return Some(status.success());
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(300));
    }
}

/// The `uv` program inside the app. The Mac app is one build for both kinds of Mac and carries both; it
/// picks by the machine, also when this program itself runs translated as an Intel one.
fn uv_name() -> &'static str {
    if cfg!(windows) {
        return "uv.exe";
    }
    if !cfg!(target_os = "macos") {
        return "uv";
    }
    let apple_silicon = Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.optional.arm64"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim() == "1")
        .unwrap_or(cfg!(target_arch = "aarch64"));
    if apple_silicon { "uv-aarch64" } else { "uv-x86_64" }
}

/// The downloadable build: install or update the backend's Python environment, then start the backend.
fn start_packaged(app: &AppHandle) {
    let state = app.state::<Backend>();
    let fail = |what: String| state.say(&format!("failed: {what}"));
    let Ok(resources) = app.path().resource_dir().map(plain) else { return fail("the app's own files were not found".into()) };
    let support = match std::env::var_os("SFX_SUPPORT_DIR") {
        Some(dir) => PathBuf::from(dir),
        // On Windows the installer puts the app itself in %LOCALAPPDATA%\SFX Librarian, so the data goes in
        // the folder named after the app's identifier beside it.
        None if cfg!(windows) => match app.path().app_local_data_dir() {
            Ok(dir) => dir,
            Err(e) => return fail(format!("no folder for the app's data: {e}")),
        },
        None => match app.path().local_data_dir() {
            Ok(dir) => dir.join("SFX Librarian"),
            Err(e) => return fail(format!("no folder for the app's data: {e}")),
        },
    };
    let backend = resources.join("backend");
    let uv = resources.join("bin").join(uv_name());
    let venv = support.join("venv");
    let python = python_in(&venv);
    let log_path = support.join("setup.log");
    if let Err(e) = fs::create_dir_all(&support) {
        return fail(format!("could not create {}: {e}", support.display()));
    }
    // The stamp is written when a setup has finished, and names the app version it was for. Without it the
    // setup is still to do, or was cut short (the app quit while downloading) and carries on from there.
    let stamp = support.join("setup-done");
    let version = app.package_info().version.to_string();
    let done_for = fs::read_to_string(&stamp).unwrap_or_default();
    *state.log.lock().unwrap() = Some(log_path.clone());
    state.say(if done_for.is_empty() {
        "installing"
    } else if done_for.trim() != version && done_for.trim() != RECHECK {
        "updating"
    } else {
        "checking"
    });

    // Quick when nothing changed; after an app update it brings the packages in line with the new version.
    // A slow connection can time a download out part-way. What was fetched is kept, so trying again
    // carries on from there: the first setup gets a few goes before giving up.
    // With the stamp naming this version and the environment in place there is nothing to bring in line, and
    // the check is left out: on a disk that has just been started it reads through every installed package.
    let settled = done_for.trim() == version && python.exists();
    let tries = if settled { 0 } else if done_for.is_empty() { 4 } else { 1 };
    let mut synced = false;
    for attempt in 0..tries {
        let log = fs::OpenOptions::new().create(true).write(true).truncate(attempt == 0).append(attempt > 0).open(&log_path);
        let log = log.and_then(|f| Ok((f.try_clone()?, f)));
        let mut sync = background(&uv);
        sync.args(["sync", "--frozen", "--no-install-project", "--no-dev", "--project"])
            .arg(&backend)
            .env("UV_PROJECT_ENVIRONMENT", &venv)
            .env("UV_CACHE_DIR", support.join("uv-cache"))
            .env("UV_PYTHON_INSTALL_DIR", support.join("python"))
            .env("UV_PYTHON_PREFERENCE", "only-managed")
            .env("UV_NO_PROGRESS", "1")
            .env("UV_HTTP_TIMEOUT", "300")
            .stdin(Stdio::null());
        if let Ok((out, err)) = log {
            sync.stdout(out).stderr(err);
        }
        synced = match sync.spawn() {
            Ok(child) => {
                if !keep(&state, child) {
                    return;
                }
                match wait_kept(&state) {
                    Some(ok) => ok,
                    None => return, // quitting
                }
            }
            Err(e) => {
                eprintln!("could not run {}: {e}", uv.display());
                false
            }
        };
        if synced {
            break;
        }
    }
    if !synced && done_for.is_empty() {
        return fail(format!(
            "the first-time setup did not finish. It needs an internet connection; quit and open the app to try again. Details are in {}",
            log_path.display()
        ));
    }
    // An update that could not be fetched (no connection) still leaves the installed environment usable.
    if synced {
        let _ = fs::write(&stamp, &version);
    }
    state.say("starting");
    let began = std::time::Instant::now();

    let mut cmd = serve(&python, &backend);
    cmd.env("SFX_HOME", support.join("data")).env("PYTHONPYCACHEPREFIX", support.join("pycache"));
    cmd.env("SFX_APP_VERSION", VERSION);
    if let Ok(t) = OPENED.get_or_init(std::time::SystemTime::now).duration_since(std::time::UNIX_EPOCH) {
        cmd.env("SFX_APP_OPENED", format!("{:.3}", t.as_secs_f64()));
    }
    let backend_log = support.join("backend.log");
    if let Ok((out, err)) = File::create(&backend_log).and_then(|f| Ok((f.try_clone()?, f))) {
        cmd.stdout(out).stderr(err);
    }
    // The backend says what it is doing as it starts; the window shows the latest line.
    *state.log.lock().unwrap() = Some(backend_log.clone());
    match cmd.spawn() {
        Ok(child) => {
            if !keep(&state, child) {
                return;
            }
            // It runs until the app quits. If it stops by itself, say so instead of waiting for ever.
            if wait_kept(&state).is_some() && !state.quitting.load(Ordering::SeqCst) {
                // One that stops straight away may have a damaged environment: the next start checks it.
                if settled && began.elapsed() < Duration::from_secs(60) {
                    let _ = fs::write(&stamp, RECHECK);
                }
                fail(format!(
                    "the search engine stopped unexpectedly. Quit SFX Librarian and open it again. Details are in {}",
                    backend_log.display()
                ));
            }
        }
        Err(e) => fail(format!("could not start the search backend: {e}")),
    }
}

/// An AppImage is one file with no installer, so nothing puts the app in the system's list of apps. Run
/// as one, the app adds itself (an entry in ~/.local/share/applications and its icon), pointing at
/// wherever the file is now. A .deb brings its own entry and is left alone.
#[cfg(target_os = "linux")]
fn register_launcher() {
    let (Some(appimage), Some(appdir), Some(home)) =
        (std::env::var_os("APPIMAGE"), std::env::var_os("APPDIR"), std::env::var_os("HOME"))
    else {
        return;
    };
    let share = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
        .unwrap_or_else(|| PathBuf::from(home).join(".local/share"));
    let entry = format!(
        "[Desktop Entry]\nType=Application\nName=SFX Librarian\nComment=Find sound effects in your libraries\n\
         Exec=\"{}\"\nIcon=sfx-librarian\nTerminal=false\nCategories=AudioVideo;Audio;\nStartupWMClass=sfx-librarian\n",
        PathBuf::from(appimage).display()
    );
    let file = share.join("applications/sfx-librarian.desktop");
    if fs::read_to_string(&file).is_ok_and(|have| have == entry) {
        return;
    }
    for size in ["256x256@2", "128x128", "32x32"] {
        let icon = format!("icons/hicolor/{size}/apps/sfx-librarian.png");
        let to = share.join(&icon);
        if let Some(folder) = to.parent() {
            let _ = fs::create_dir_all(folder);
            let _ = fs::copy(PathBuf::from(&appdir).join("usr/share").join(&icon), to);
        }
    }
    if let Some(folder) = file.parent() {
        let _ = fs::create_dir_all(folder);
        let _ = fs::write(&file, entry);
    }
}

fn start_backend(app: &AppHandle) {
    if backend_running() {
        let answering = who_answers();
        let theirs = answering.as_ref().map(|a| a.user.as_str()).unwrap_or("");
        if !theirs.is_empty() && me().is_some_and(|mine| mine != theirs) {
            app.state::<Backend>().say(
                "failed: SFX Librarian is open in another user account on this computer. Quit it there, or log that \
                 account out, then open SFX Librarian here again.",
            );
            return;
        }
        // The downloadable build runs its own backend. One of another version, or one that does not answer,
        // was left behind by an earlier version of the app: it is replaced. A build from a checkout leaves
        // whatever is answering alone (it was started by hand: `uv run sfx serve`).
        let ours = answering.as_ref().is_some_and(|a| a.app == VERSION);
        if !DIST || ours || !stop_leftover(answering.and_then(|a| a.pid)) {
            return;
        }
    }
    if DIST {
        let app = app.clone();
        std::thread::spawn(move || start_packaged(&app));
        return;
    }
    let dir = checkout_dir();
    match serve(&python_in(&dir.join(".venv")), &dir).spawn() {
        Ok(child) => {
            keep(&app.state::<Backend>(), child);
        }
        Err(e) => eprintln!("could not start the backend in {}: {e}", dir.display()),
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_drag::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(Backend::default())
        .invoke_handler(tauri::generate_handler![setup_state, setup_detail, update_check, update_install, reveal])
        .setup(|app| {
            OPENED.get_or_init(std::time::SystemTime::now);
            #[cfg(target_os = "linux")]
            if DIST {
                register_launcher();
            }
            start_backend(app.handle());
            // For trying an update without a click: SFX_UPDATE_ON_LAUNCH=1 installs a newer version at once.
            if DIST && std::env::var_os("SFX_UPDATE_ON_LAUNCH").is_some() {
                let handle = app.handle().clone();
                tauri::async_runtime::spawn(async move {
                    if let Err(e) = update_install(handle).await {
                        eprintln!("update: {e}");
                    }
                });
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building the app")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                // Only stops what this app started itself.
                let state = app.state::<Backend>();
                state.quitting.store(true, Ordering::SeqCst);
                let child = state.child.lock().unwrap().take();
                if let Some(mut child) = child {
                    stop(&mut child);
                }
            }
        });
}
