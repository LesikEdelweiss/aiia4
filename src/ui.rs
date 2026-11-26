//! Интерфейс на egui: ввод, результат, графики принадлежности и 3D-поверхности.

use std::time::{Duration, Instant};

use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotPoints, VLine};
use egui_plot3d::{ColorBar, ColorMap, ColorScale, Plot as Plot3d, SurfaceGrid};

use crate::engine::{grid_value, Inference, Inputs, Model};
use crate::worker::{SurfaceData, SurfaceKind, Update, Worker, SURFACE_RESOLUTION};

/// Задержка перед пересчётом, чтобы перетаскивание слайдера не считало
/// поверхности на каждое промежуточное значение.
const DEBOUNCE: Duration = Duration::from_millis(180);

const CURVE_COLORS: [egui::Color32; 3] = [
    egui::Color32::from_rgb(0x4c, 0x9a, 0xff),
    egui::Color32::from_rgb(0x3d, 0xd5, 0x6b),
    egui::Color32::from_rgb(0xff, 0x9f, 0x43),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Membership,
    Surfaces,
    Rules,
}

/// Числовое поле ввода: текст — источник истины, значение — результат разбора.
struct NumberField {
    text: String,
    value: Option<f64>,
}

impl NumberField {
    fn new(value: f64) -> Self {
        Self {
            text: format!("{value}"),
            value: Some(value),
        }
    }

    fn set(&mut self, value: f64) {
        self.text = format!("{value}");
        self.value = Some(value);
    }

    fn is_valid(&self) -> bool {
        self.value.is_some()
    }
}

pub struct App {
    worker: Worker,
    model: Option<Model>,
    curves: Vec<Vec<f64>>,
    fatal: Option<String>,

    fields: [NumberField; 3],

    generation: u64,
    submitted: Option<Inputs>,
    dirty_since: Option<Instant>,
    inference: Option<(u64, Inference)>,
    surfaces: [Option<(u64, SurfaceData)>; 3],
    last_duration_ms: Option<u64>,
    busy: bool,
    last_error: Option<String>,

    tab: Tab,
    surface_index: usize,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let ctx = cc.egui_ctx.clone();
        let worker = Worker::spawn(move || ctx.request_repaint());
        Self {
            worker,
            model: None,
            curves: Vec::new(),
            fatal: None,
            fields: [NumberField::new(20.0), NumberField::new(50.0), NumberField::new(3.0)],
            generation: 0,
            submitted: None,
            dirty_since: Some(Instant::now()),
            inference: None,
            surfaces: [None, None, None],
            last_duration_ms: None,
            busy: true,
            last_error: None,
            tab: Tab::Membership,
            surface_index: 0,
        }
    }

    fn inputs(&self) -> Option<Inputs> {
        Some(Inputs {
            temperature: self.fields[0].value?,
            humidity: self.fields[1].value?,
            wind: self.fields[2].value?,
        })
    }

    /// Входы, к которым относится показанный результат: последние
    /// отправленные в расчёт. Пока идёт пересчёт, графики и подписи остаются
    /// согласованными с числами, а не «убегают» за слайдером.
    fn display_inputs(&self) -> Option<Inputs> {
        self.submitted.or_else(|| self.inputs())
    }

    /// Пользователь изменил входы, но пересчёт ещё не отправлен/не завершён.
    fn is_pending(&self) -> bool {
        match (self.inputs(), self.submitted) {
            (Some(current), Some(submitted)) => current != submitted,
            (None, _) => true,
            _ => false,
        }
    }

    fn poll_updates(&mut self) {
        while let Some(update) = self.worker.try_recv() {
            match update {
                Update::Ready { model, curves } => {
                    self.model = Some(model);
                    self.curves = curves;
                }
                Update::Inference { generation, result } => {
                    if generation == self.generation {
                        match result {
                            Ok(inference) => {
                                self.inference = Some((generation, inference));
                                self.last_error = None;
                            }
                            Err(error) => {
                                self.last_error = Some(error);
                                self.inference = None;
                            }
                        }
                    }
                }
                Update::Surface { generation, data } => {
                    if generation == self.generation {
                        let index = data.kind.index();
                        self.surfaces[index] = Some((generation, data));
                    }
                }
                Update::Finished { generation, millis } => {
                    if generation == self.generation {
                        self.busy = false;
                        self.last_duration_ms = Some(millis);
                    }
                }
                Update::Fatal(message) => {
                    // Первое (конкретное) сообщение важнее последующих
                    // «поток завершился» при опросе закрытого канала.
                    if self.fatal.is_none() {
                        self.fatal = Some(message);
                    }
                    self.busy = false;
                    break;
                }
            }
        }
    }

    /// Отправляет расчёт, если входы изменились и выдержана пауза.
    fn maybe_submit(&mut self, ctx: &egui::Context) {
        if self.fatal.is_some() || self.model.is_none() {
            return;
        }
        let Some(inputs) = self.inputs() else {
            return;
        };
        if self.submitted == Some(inputs) {
            self.dirty_since = None;
            return;
        }
        if self.submitted.is_none() {
            // Первый расчёт — без задержки.
            self.dirty_since = None;
        } else {
            let since = *self.dirty_since.get_or_insert_with(Instant::now);
            let elapsed = since.elapsed();
            if elapsed < DEBOUNCE {
                ctx.request_repaint_after(DEBOUNCE.saturating_sub(elapsed));
                return;
            }
            self.dirty_since = None;
        }
        self.generation = self.worker.request(inputs);
        self.submitted = Some(inputs);
        self.busy = true;
        self.last_error = None;
        self.surfaces = [None, None, None];
    }

    fn curve(&self, model: &Model, variable: usize, term: usize) -> &[f64] {
        let offset: usize = model
            .variables
            .iter()
            .take(variable)
            .map(|variable| variable.term_count())
            .sum();
        self.curves
            .get(offset + term)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn membership_plots(&self, ui: &mut egui::Ui) {
        let (Some(model), Some(inputs)) = (&self.model, self.display_inputs()) else {
            return;
        };
        let inference = self
            .inference
            .as_ref()
            .filter(|(generation, _)| *generation == self.generation)
            .map(|(_, inference)| inference);

        egui::ScrollArea::vertical().show(ui, |ui| {
            for vi in 0..model.variables.len() {
                let variable = &model.variables[vi];
                let is_output = vi + 1 == model.variables.len();
                let title = if is_output {
                    format!("{} ({})", variable.label(), variable.unit())
                } else {
                    format!(
                        "{} ({}) — текущее значение {:.1} {}",
                        variable.label(),
                        variable.unit(),
                        inputs.get(vi),
                        variable.unit()
                    )
                };
                ui.label(egui::RichText::new(title).strong());

                let plot = Plot::new(("membership", vi))
                    .legend(Legend::default())
                    .height(190.0)
                    .include_y(0.0)
                    .include_y(1.06)
                    .include_x(variable.min)
                    .include_x(variable.max)
                    .allow_scroll(false);

                plot.show(ui, |plot_ui| {
                    for ti in 0..variable.term_count() {
                        let curve = self.curve(model, vi, ti);
                        let points: PlotPoints = curve
                            .iter()
                            .enumerate()
                            .map(|(i, mu)| {
                                [
                                    grid_value(curve.len(), variable.min, variable.max, i),
                                    *mu,
                                ]
                            })
                            .collect();
                        plot_ui.line(
                            Line::new(variable.term_label(ti), points)
                                .color(CURVE_COLORS[ti % CURVE_COLORS.len()])
                                .width(2.0),
                        );
                    }

                    if is_output {
                        if let Some(inference) = inference {
                            let samples = inference.aggregate.len();
                            let points: PlotPoints = inference
                                .aggregate
                                .iter()
                                .enumerate()
                                .map(|(i, mu)| {
                                    [
                                        grid_value(samples, variable.min, variable.max, i),
                                        *mu,
                                    ]
                                })
                                .collect();
                            plot_ui.line(
                                Line::new("агрегированное множество", points)
                                    .color(egui::Color32::from_rgb(0xd9, 0x5b, 0xd9))
                                    .width(2.0)
                                    .fill(0.0),
                            );
                            if let Some(estimate) = &inference.estimate {
                                plot_ui.vline(
                                    VLine::new(
                                        format!("центроид {:.2} ч", estimate.hours),
                                        estimate.hours,
                                    )
                                    .color(egui::Color32::WHITE)
                                    .width(1.5),
                                );
                            }
                        }
                    } else if let Some(value) = variable_input(inputs, vi) {
                        plot_ui.vline(
                            VLine::new("вход", value)
                                .color(egui::Color32::from_gray(200))
                                .width(1.0),
                        );
                    }
                });
                ui.add_space(8.0);
            }
        });
    }

    fn surface_plots(&mut self, ui: &mut egui::Ui) {
        let (Some(model), Some(inputs)) = (&self.model, self.display_inputs()) else {
            return;
        };
        let kinds = SurfaceKind::ALL;
        ui.horizontal(|ui| {
            for (index, kind) in kinds.iter().enumerate() {
                let x = &model.variables[kind.x_var()];
                let y = &model.variables[kind.y_var()];
                let label = format!("{} × {}", x.label(), y.label());
                ui.selectable_value(&mut self.surface_index, index, label);
            }
        });
        ui.separator();

        let kind = kinds[self.surface_index];
        let x_var = &model.variables[kind.x_var()];
        let y_var = &model.variables[kind.y_var()];
        let fixed = &model.variables[kind.fixed_var()];

        ui.label(format!(
            "z = время высыхания, ч. Фиксировано: {} = {:.1} {}",
            fixed.label().to_lowercase(),
            kind.fixed_value(&inputs),
            fixed.unit()
        ));

        let Some((generation, data)) = &self.surfaces[self.surface_index] else {
            if self.busy {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Считаю поверхность…");
                });
            } else {
                ui.colored_label(egui::Color32::LIGHT_RED, "Поверхность не рассчитана.");
            }
            return;
        };
        if *generation != self.generation {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Обновляю поверхность…");
            });
            return;
        }

        if data.holes > 0 {
            ui.colored_label(
                egui::Color32::YELLOW,
                format!(
                    "{} ячеек без активных правил — на поверхности они не отрисованы.",
                    data.holes
                ),
            );
        }

        let output = model.output();
        let scale = ColorScale::new(output.min..=output.max, ColorMap::Viridis);
        let grid = SurfaceGrid::from_heights(
            x_var.min..=x_var.max,
            y_var.min..=y_var.max,
            [SURFACE_RESOLUTION, SURFACE_RESOLUTION],
            &data.values,
        );

        Plot3d::new(("surface3d", self.surface_index))
            .x_axis_label(format!("{} ({})", x_var.label(), x_var.unit()))
            .y_axis_label(format!("{} ({})", y_var.label(), y_var.unit()))
            .z_axis_label("часы")
            .show(ui, |plot_ui| {
                plot_ui.surface(
                    grid.surface("время высыхания")
                        .color_by(|point| point.z, &scale),
                );
            });
        ui.add(ColorBar::new("время высыхания, ч", &scale));
        ui.label(
            egui::RichText::new("ЛКМ — вращение, ПКМ/Shift — сдвиг, колесо — масштаб, двойной клик — сброс.")
                .small()
                .weak(),
        );
    }

    fn rules_table(&self, ui: &mut egui::Ui) {
        let Some(model) = &self.model else {
            return;
        };
        let inference = self
            .inference
            .as_ref()
            .filter(|(generation, _)| *generation == self.generation)
            .map(|(_, inference)| inference);

        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Grid::new("rules")
                .num_columns(5)
                .striped(true)
                .spacing([14.0, 6.0])
                .show(ui, |ui| {
                    for header in ["№", "Условие", "", "Следствие", "Сила"] {
                        ui.label(egui::RichText::new(header).strong());
                    }
                    ui.end_row();

                    for (index, rule) in model.rules.iter().enumerate() {
                        let lhs_var = &model.variables[rule.lhs.0];
                        let rhs_var = &model.variables[rule.rhs.0];
                        let output = model.output();
                        let condition = format!(
                            "{} = «{}» {} {} = «{}»",
                            lhs_var.label(),
                            lhs_var.term_label(rule.lhs.1),
                            rule.op.label(),
                            rhs_var.label().to_lowercase(),
                            rhs_var.term_label(rule.rhs.1)
                        );
                        ui.label(format!("R{}", rule.id));
                        ui.label(condition);
                        ui.label("->");
                        ui.label(format!(
                            "«{}»",
                            output.term_label(rule.output_term)
                        ));
                        let strength = inference.map(|inf| inf.firing[index]).unwrap_or(0.0);
                        ui.add(
                            egui::ProgressBar::new(strength as f32)
                                .desired_width(140.0)
                                .text(format!("{strength:.2}")),
                        );
                        ui.end_row();
                    }
                });
        });
    }

    fn summary(&self, ui: &mut egui::Ui) {
        if self.model.is_none() {
            if self.fatal.is_none() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Загружаю нечёткую модель…");
                });
            }
            return;
        }
        let inference = self
            .inference
            .as_ref()
            .filter(|(generation, _)| *generation == self.generation)
            .map(|(_, inference)| inference);

        if let Some(error) = &self.last_error {
            ui.colored_label(egui::Color32::LIGHT_RED, error);
        }

        match inference {
            Some(inference) => match &inference.estimate {
                Some(estimate) => {
                    ui.label(egui::RichText::new("Время высыхания").weak());
                    ui.label(
                        egui::RichText::new(format!("{:.2} ч", estimate.hours))
                            .size(34.0)
                            .strong(),
                    );
                    ui.label(
                        egui::RichText::new(estimate.category.label())
                            .size(16.0)
                            .color(egui::Color32::from_rgb(0x7d, 0xd8, 0x8a)),
                    );
                    ui.add_space(4.0);
                    ui.label(estimate.recommendation.text());
                    ui.add_space(6.0);
                    let active = inference.active_rules().count();
                    ui.label(format!(
                        "Активных правил: {active} из {}",
                        self.model.as_ref().map(|m| m.rules.len()).unwrap_or(0)
                    ));
                }
                None => {
                    ui.colored_label(
                        egui::Color32::YELLOW,
                        "Ни одно правило не активировано при таких входных данных.",
                    );
                }
            },
            None => {
                if self.busy {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Расчёт…");
                    });
                } else {
                    ui.weak("Введите корректные значения.");
                }
            }
        }

        if self.is_pending() {
            ui.add_space(4.0);
            ui.colored_label(
                egui::Color32::from_rgb(0xf0, 0xc0, 0x50),
                "Значения изменены — результат обновится через мгновение.",
            );
        }

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if self.busy {
                ui.spinner();
                ui.label("Считаю поверхности…");
            } else if let Some(millis) = self.last_duration_ms {
                ui.weak(format!("Полный пересчёт: {millis} мс"));
            }
        });
    }
}

fn variable_input(inputs: Inputs, index: usize) -> Option<f64> {
    match index {
        0 => Some(inputs.temperature),
        1 => Some(inputs.humidity),
        2 => Some(inputs.wind),
        _ => None,
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_updates();
        self.maybe_submit(&ctx);

        egui::Panel::top("header").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Время высыхания белья — нечёткая модель Мамдани");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.weak("Лабораторная работа №4, вариант №3 · Rust + Scheme");
                });
            });
        });

        if let Some(fatal) = &self.fatal {
            egui::Panel::top("fatal").show(ui, |ui| {
                ui.colored_label(
                    egui::Color32::LIGHT_RED,
                    format!("Критическая ошибка: {fatal}"),
                );
            });
        }

        egui::Panel::left("controls")
            .resizable(false)
            .exact_size(330.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                ui.label(egui::RichText::new("Входные данные").strong());
                ui.add_space(4.0);

                let Some(model) = &self.model else {
                    ui.spinner();
                    return;
                };
                let rows: Vec<(String, f64, f64, &'static str)> = model
                    .inputs()
                    .iter()
                    .map(|v| (v.label().to_owned(), v.min, v.max, v.unit()))
                    .collect();
                let mut changed = false;
                for (index, (label, min, max, unit)) in rows.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.add_sized([120.0, 18.0], egui::Label::new(label));
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut self.fields[index].text)
                                    .desired_width(60.0),
                            )
                            .changed()
                        {
                            let parsed = self.fields[index].text.trim().parse::<f64>();
                            self.fields[index].value = parsed
                                .ok()
                                .filter(|v| v.is_finite() && *v >= *min && *v <= *max);
                            changed = true;
                        }
                        ui.label(*unit);
                    });

                    let mut slider_value = self.fields[index]
                        .value
                        .unwrap_or((min + max) / 2.0);
                    if ui
                        .add(egui::Slider::new(&mut slider_value, *min..=*max))
                        .changed()
                    {
                        self.fields[index].set(round_to(slider_value, 1));
                        changed = true;
                    }

                    if !self.fields[index].is_valid() {
                        ui.colored_label(
                            egui::Color32::LIGHT_RED,
                            format!(
                                "Введите число от {:.0} до {:.0} {}",
                                min, max, unit
                            ),
                        );
                    }
                    ui.add_space(4.0);
                }

                if changed {
                    self.dirty_since = Some(Instant::now());
                }

                ui.add_space(6.0);
                ui.separator();
                self.summary(ui);
            });

        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, Tab::Membership, "Функции принадлежности");
                ui.selectable_value(&mut self.tab, Tab::Surfaces, "3D-поверхности");
                ui.selectable_value(&mut self.tab, Tab::Rules, "Правила");
            });
            ui.separator();
            match self.tab {
                Tab::Membership => self.membership_plots(ui),
                Tab::Surfaces => self.surface_plots(ui),
                Tab::Rules => self.rules_table(ui),
            }
        });
    }
}

fn round_to(value: f64, digits: i32) -> f64 {
    let factor = 10f64.powi(digits);
    (value * factor).round() / factor
}

