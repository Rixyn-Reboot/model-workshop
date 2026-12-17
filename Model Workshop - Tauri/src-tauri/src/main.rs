// Always hide the console window: a stray cmd window next to the app invites
// accidental closure (which would kill the app), and engine output is logged
// to %TEMP%\mwtauri-engine.log instead of a console.
#![windows_subsystem = "windows"]

fn main() {
    model_workshop_tauri::run()
}