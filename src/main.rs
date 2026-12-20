#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod engine;
mod print;
mod render;
mod scenario;
mod session;
mod sim;
mod wheel;

fn usage() -> String {
    format!(
        "usage: suminagashi [(--scenario <name> | --load <file.sumi>) [--out <file.png>] [--size <W>x<H>] [--save <file.sumi>] [--print <file.png>] [--print-width <W>] [--paper <cream,untreated,bubbles>] [--svg <file.svg>]]\nscenarios: {}",
        scenario::NAMES.join(", ")
    )
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
    let source = match (arg("--scenario"), arg("--load")) {
        (Some(name), None) => Some(scenario::Source::Script(name)),
        (None, Some(path)) => Some(scenario::Source::Session(path)),
        (Some(_), Some(_)) => {
            eprintln!("give --scenario or --load, not both\n{}", usage());
            std::process::exit(2);
        }
        (None, None) => None,
    };
    if let Some(source) = source {
        let out = arg("--out").unwrap_or_else(|| format!("out/{}.png", source.stem()));
        let size = arg("--size")
            .and_then(|s| {
                let (w, h) = s.split_once('x')?;
                Some([w.parse().ok()?, h.parse().ok()?])
            })
            .unwrap_or([1600, 1160]);
        let paper = match arg("--paper").map(|p| print::Paper::parse(&p)).transpose() {
            Ok(p) => p.unwrap_or_default(),
            Err(e) => {
                eprintln!("{e}\n{}", usage());
                std::process::exit(2);
            }
        };
        let outs = scenario::Outputs {
            bath: out,
            size,
            print: arg("--print"),
            print_width: arg("--print-width").and_then(|w| w.parse().ok()).unwrap_or(print::EXPORT_W),
            paper,
            svg: arg("--svg"),
            save: arg("--save"),
        };
        if let Err(e) = scenario::run(&source, &outs) {
            eprintln!("{e}\n{}", usage());
            std::process::exit(1);
        }
    } else if !args.is_empty() {
        eprintln!("{}", usage());
        std::process::exit(2);
    } else if let Err(e) = run_window() {
        eprintln!("suminagashi: {e}");
        std::process::exit(1);
    }
}

fn run_window() -> eframe::Result {
    use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
    // egui's own device, plus the feature that allows 8x multisampling.
    let mut setup = WgpuSetupCreateNew::without_display_handle();
    let plain = setup.device_descriptor.clone();
    setup.device_descriptor = std::sync::Arc::new(move |adapter| {
        let mut d = plain(adapter);
        d.required_features |= render::wanted_features(adapter);
        d
    });
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Suminagashi")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([900.0, 600.0]),
        multisampling: 0,
        wgpu_options: WgpuConfiguration { wgpu_setup: WgpuSetup::CreateNew(setup), ..Default::default() },
        ..Default::default()
    };
    eframe::run_native("Suminagashi", options, Box::new(|cc| Ok(Box::new(app::App::new(cc)))))
}
