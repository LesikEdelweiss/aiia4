//! Точка входа GUI-приложения.

use aiia4::ui::App;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Время высыхания белья — нечёткая модель Мамдани")
            .with_inner_size([1280.0, 860.0])
            .with_min_inner_size([980.0, 640.0]),
        ..Default::default()
    };
    eframe::run_native(
        "aiia4",
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc)))),
    )
}
