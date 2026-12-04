//! Native shell: a window for the web UI, native file drag-out (the drag plugin),
//! and starting/stopping the Python search backend.

use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use tauri::{Manager, RunEvent};

const PORT: u16 = 47810;

struct Backend(Mutex<Option<Child>>);

fn backend_running() -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], PORT));
    TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok()
}

/// Folder holding the Python backend. Defaults to the checkout this app was
/// built from; set SFX_BACKEND_DIR to point somewhere else.
fn backend_dir() -> PathBuf {
    std::env::var_os("SFX_BACKEND_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../backend")))
}

fn start_backend() -> Option<Child> {
    if backend_running() {
        return None; // already started by hand (`uv run sfx serve`); leave it alone
    }
    let dir = backend_dir();
    match Command::new(dir.join(".venv/bin/python"))
        .args(["-m", "sfx.cli", "serve", "--quiet"])
        .current_dir(&dir)
        .stdin(Stdio::null())
        .spawn()
    {
        Ok(child) => Some(child),
        Err(e) => {
            eprintln!("could not start the backend in {}: {e}", dir.display());
            None
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_drag::init())
        .manage(Backend(Mutex::new(None)))
        .setup(|app| {
            *app.state::<Backend>().0.lock().unwrap() = start_backend();
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building the app")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                // Only stops a backend this app started itself.
                if let Some(mut child) = app.state::<Backend>().0.lock().unwrap().take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        });
}
