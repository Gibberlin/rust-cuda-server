#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(windows)]
#[no_mangle]
pub static NvOptimusEnablement: u32 = 1;

#[cfg(windows)]
#[no_mangle]
pub static AmdPowerXpressRequestHighPerformance: u32 = 1;

mod config;
mod preflight;
mod server_manager;

use config::{load_settings, save_settings, AppSettings};
use preflight::{
    estimate_model_vram_fit, run_preflight_checks, validate_model, ModelValidationInfo,
    PreflightReport, VramFitReport,
};
use server_manager::{ServerManager, ServerStatus, StartServerOutcome};
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Emitter, Manager, State, WindowEvent};
use tauri_plugin_autostart::{MacosLauncher, ManagerExt};
use tauri_plugin_dialog::DialogExt;

struct AppState {
    server: ServerManager,
}

#[tauri::command]
fn run_preflight(model_path: Option<String>) -> PreflightReport {
    let settings = load_settings();
    let mp = model_path.or_else(|| {
        if settings.model_path.is_empty() {
            None
        } else {
            Some(settings.model_path)
        }
    });
    run_preflight_checks(2.0, mp.as_deref())
}

#[tauri::command]
fn check_model(path: String) -> ModelValidationInfo {
    validate_model(&path)
}

#[tauri::command]
fn get_settings() -> AppSettings {
    load_settings()
}

#[tauri::command]
fn save_app_settings(app: tauri::AppHandle, settings: AppSettings) -> Result<AppSettings, String> {
    save_settings(&settings)?;
    let autostart = app.autolaunch();
    if settings.launch_on_startup {
        let _ = autostart.enable();
    } else {
        let _ = autostart.disable();
    }
    Ok(settings)
}

#[tauri::command]
fn pick_model_file(app: tauri::AppHandle) -> Option<String> {
    app.dialog()
        .file()
        .add_filter("GGUF Models", &["gguf"])
        .blocking_pick_file()
        .map(|p| p.to_string())
}

#[tauri::command]
fn check_vram_fit(path: String) -> Result<VramFitReport, String> {
    estimate_model_vram_fit(&path)
}

#[tauri::command]
fn start_server(
    state: State<AppState>,
    offload_choice: Option<String>,
) -> Result<StartServerOutcome, String> {
    let settings = load_settings();
    state
        .server
        .start_with_choice(&settings, offload_choice.as_deref())
}

#[tauri::command]
fn stop_server(state: State<AppState>) -> ServerStatus {
    state.server.stop();
    state.server.get_status()
}

#[tauri::command]
fn restart_server(
    state: State<AppState>,
    offload_choice: Option<String>,
) -> Result<StartServerOutcome, String> {
    let settings = load_settings();
    state
        .server
        .start_with_choice(&settings, offload_choice.as_deref())
}

#[tauri::command]
fn get_status(state: State<AppState>) -> ServerStatus {
    state.server.get_status()
}

#[tauri::command]
fn get_logs(state: State<AppState>) -> Vec<String> {
    state.server.get_logs()
}

fn show_main_window(app: &tauri::AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.show();
        let _ = win.unminimize();
        let _ = win.set_focus();
    }
}

fn main() {
    let server_mgr = ServerManager::new();

    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            show_main_window(app);
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_autostart::init(
            MacosLauncher::LaunchAgent,
            None,
        ))
        .manage(AppState {
            server: server_mgr.clone(),
        })
        .setup(move |app| {
            let open_item = MenuItem::with_id(app, "open", "Open Dashboard", true, None::<&str>)?;
            let settings_item = MenuItem::with_id(app, "settings", "Settings", true, None::<&str>)?;
            let toggle_item =
                MenuItem::with_id(app, "toggle", "Start / Stop Server", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;

            let menu = Menu::with_items(app, &[&open_item, &settings_item, &toggle_item, &quit_item])?;

            let mut tray_builder = TrayIconBuilder::new()
                .menu(&menu)
                .tooltip("llama-rs-cuda")
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "open" => {
                        show_main_window(app);
                        let _ = app.emit("navigate", "dashboard");
                    }
                    "settings" => {
                        show_main_window(app);
                        let _ = app.emit("navigate", "settings");
                    }
                    "toggle" => {
                        let st = app.state::<AppState>();
                        if st.server.get_status().running {
                            st.server.stop();
                        } else {
                            let cfg = load_settings();
                            if let Ok(StartServerOutcome::NeedsOffload { vram }) =
                                st.server.start_with_choice(&cfg, None)
                            {
                                show_main_window(app);
                                let _ = app.emit("vram-offload-needed", vram);
                            }
                        }
                    }
                    "quit" => {
                        let st = app.state::<AppState>();
                        st.server.stop();
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        show_main_window(tray.app_handle());
                    }
                });

            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            tray_builder.build(app)?;

            let settings = load_settings();
            if settings.auto_start_server && !settings.model_path.is_empty() {
                let report = run_preflight_checks(2.0, Some(&settings.model_path));
                if report.all_required_passed {
                    let mgr = server_mgr.clone();
                    let handle = app.handle().clone();
                    std::thread::spawn(move || {
                        if let Ok(StartServerOutcome::NeedsOffload { vram }) =
                            mgr.start_with_choice(&settings, None)
                        {
                            let _ = handle.emit("vram-offload-needed", vram);
                        }
                    });
                }
            }

            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let settings = load_settings();
                if settings.minimize_to_tray {
                    let _ = window.hide();
                    api.prevent_close();
                } else {
                    let st = window.app_handle().state::<AppState>();
                    st.server.stop();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            run_preflight,
            check_model,
            check_vram_fit,
            get_settings,
            save_app_settings,
            pick_model_file,
            start_server,
            stop_server,
            restart_server,
            get_status,
            get_logs
        ])
        .run(tauri::generate_context!())
        .expect("error while running llama-rs-cuda desktop");
}
