//! Фоновый расчёт: единственный владелец рантайма Scheme.
//!
//! UI отправляет снимок входов, воркер считает нечёткий вывод и три
//! 3D-поверхности 40×40, публикуя результаты порциями. Новая заявка
//! вытесняет текущую между строками сетки, поэтому перетаскивание слайдера
//! не копит очередь.

use std::cell::Cell;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::engine::{grid_value, Engine, Inference, Inputs, Model};

/// Разрешение сетки 3D-поверхностей по каждой оси.
pub const SURFACE_RESOLUTION: usize = 40;

/// Какая пара входов откладывается по осям; третий вход фиксируется.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceKind {
    /// Ось X — температура, ось Y — влажность, фиксируется ветер.
    TemperatureHumidity,
    /// Ось X — температура, ось Y — ветер, фиксируется влажность.
    TemperatureWind,
    /// Ось X — влажность, ось Y — ветер, фиксируется температура.
    HumidityWind,
}

impl SurfaceKind {
    pub const ALL: [SurfaceKind; 3] = [
        SurfaceKind::TemperatureHumidity,
        SurfaceKind::TemperatureWind,
        SurfaceKind::HumidityWind,
    ];

    pub fn x_var(self) -> usize {
        match self {
            Self::TemperatureHumidity | Self::TemperatureWind => 0,
            Self::HumidityWind => 1,
        }
    }

    pub fn y_var(self) -> usize {
        match self {
            Self::TemperatureHumidity => 1,
            Self::TemperatureWind | Self::HumidityWind => 2,
        }
    }

    pub fn fixed_var(self) -> usize {
        match self {
            Self::TemperatureHumidity => 2,
            Self::TemperatureWind => 1,
            Self::HumidityWind => 0,
        }
    }

    pub fn fixed_value(self, inputs: &Inputs) -> f64 {
        inputs.get(self.fixed_var())
    }

    /// Позиция в массиве поверхностей UI.
    pub fn index(self) -> usize {
        match self {
            Self::TemperatureHumidity => 0,
            Self::TemperatureWind => 1,
            Self::HumidityWind => 2,
        }
    }

    pub fn inputs_for(self, x: f64, y: f64, inputs: &Inputs) -> Inputs {
        let mut out = *inputs;
        match self {
            Self::TemperatureHumidity => {
                out.temperature = x;
                out.humidity = y;
            }
            Self::TemperatureWind => {
                out.temperature = x;
                out.wind = y;
            }
            Self::HumidityWind => {
                out.humidity = x;
                out.wind = y;
            }
        }
        out
    }
}

/// Готовая поверхность отклика.
#[derive(Debug, Clone)]
pub struct SurfaceData {
    pub kind: SurfaceKind,
    pub nx: usize,
    pub ny: usize,
    /// Значения построчно (`ny` строк по `nx`), дырки заполнены соседями.
    pub values: Vec<f64>,
    /// Сколько ячеек изначально не имели значения.
    pub holes: usize,
}

impl SurfaceData {
    pub fn value(&self, ix: usize, iy: usize) -> f64 {
        self.values[iy * self.nx + ix]
    }
}

/// Сообщения воркера в UI.
#[derive(Debug)]
pub enum Update {
    /// Модель и кривые принадлежности готовы (приходит один раз).
    Ready {
        model: Model,
        curves: Vec<Vec<f64>>,
    },
    Inference {
        generation: u64,
        result: Result<Inference, String>,
    },
    Surface {
        generation: u64,
        data: SurfaceData,
    },
    Finished {
        generation: u64,
        millis: u64,
    },
    /// Движок не поднялся или умер — дальнейшие расчёты невозможны.
    Fatal(String),
}

/// Хэндл воркера со стороны UI.
pub struct Worker {
    tx: Sender<(u64, Inputs)>,
    rx: Receiver<Update>,
    handle: Option<JoinHandle<()>>,
    generation: u64,
    /// Канал закрыт — дальше опрашивать нечего.
    closed: Cell<bool>,
}

impl Worker {
    /// Запускает фоновый поток. `notify` вызывается после каждого сообщения,
    /// чтобы egui перерисовался (обычно `Context::request_repaint`).
    pub fn spawn(notify: impl Fn() + Send + 'static) -> Self {
        let (job_tx, job_rx) = mpsc::channel::<(u64, Inputs)>();
        let (update_tx, update_rx) = mpsc::channel::<Update>();
        let handle = thread::Builder::new()
            .name("fuzzy-worker".into())
            .spawn(move || run(job_rx, update_tx, Box::new(notify)))
            .expect("не удалось запустить поток расчёта");
        Self {
            tx: job_tx,
            rx: update_rx,
            handle: Some(handle),
            generation: 0,
            closed: Cell::new(false),
        }
    }

    /// Ставит задачу; возвращает номер поколения для фильтрации результатов.
    pub fn request(&mut self, inputs: Inputs) -> u64 {
        self.generation += 1;
        // Если воркер уже завершился, ошибка отправки не критична: UI увидит Fatal.
        let _ = self.tx.send((self.generation, inputs));
        self.generation
    }

    pub fn try_recv(&self) -> Option<Update> {
        match self.rx.try_recv() {
            Ok(update) => Some(update),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                // Fatal отправляем ровно один раз: иначе опрос в цикле UI
                // будет бесконечно получать одно и то же сообщение.
                if self.closed.replace(true) {
                    None
                } else {
                    Some(Update::Fatal("поток расчёта неожиданно завершился".into()))
                }
            }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Закрываем канал — воркер проснётся на recv() и завершится.
        let (dead_tx, _) = mpsc::channel();
        let _ = std::mem::replace(&mut self.tx, dead_tx);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

enum Step {
    Data(SurfaceData),
    Preempted(Option<(u64, Inputs)>),
    Failed(String),
    Shutdown,
}

fn run(job_rx: Receiver<(u64, Inputs)>, update_tx: Sender<Update>, notify: Box<dyn Fn() + Send>) {
    let engine = match Engine::new() {
        Ok(engine) => engine,
        Err(err) => {
            let _ = update_tx.send(Update::Fatal(format!(
                "Не удалось загрузить нечёткую модель: {err}"
            )));
            notify();
            return;
        }
    };

    let model = engine.model().clone();
    let mut curves = Vec::new();
    for (vi, variable) in model.variables.iter().enumerate() {
        for ti in 0..variable.term_count() {
            match engine.term_curve(vi, ti) {
                Ok(curve) => curves.push(curve),
                Err(err) => {
                    let _ = update_tx.send(Update::Fatal(format!(
                        "Не удалось получить кривую принадлежности: {err}"
                    )));
                    notify();
                    return;
                }
            }
        }
    }

    if update_tx.send(Update::Ready { model, curves }).is_err() {
        return;
    }
    notify();

    let mut pending: Option<(u64, Inputs)> = None;
    loop {
        let (generation, inputs) = match pending.take() {
            Some(job) => job,
            None => match job_rx.recv() {
                Ok(job) => job,
                Err(_) => break,
            },
        };
        let started = Instant::now();

        let result = engine.infer(inputs).map_err(|err| err.to_string());
        let failed = result.is_err();
        if update_tx
            .send(Update::Inference { generation, result })
            .is_err()
        {
            break;
        }
        notify();

        if failed {
            // Без корректного вывода поверхности считать бессмысленно;
            // главное — снять с UI флаг «считаю», иначе он зависнет.
            let millis = started.elapsed().as_millis() as u64;
            if update_tx
                .send(Update::Finished { generation, millis })
                .is_err()
            {
                break;
            }
            notify();
            continue;
        }

        let mut preempted = false;
        for kind in SurfaceKind::ALL {
            match compute_surface(&engine, kind, inputs, &job_rx) {
                Step::Data(data) => {
                    if update_tx
                        .send(Update::Surface {
                            generation,
                            data,
                        })
                        .is_err()
                    {
                        return;
                    }
                    notify();
                }
                Step::Preempted(job) => {
                    pending = job;
                    preempted = true;
                    break;
                }
                Step::Failed(message) => {
                    let _ = update_tx.send(Update::Fatal(message));
                    notify();
                    return;
                }
                Step::Shutdown => return,
            }
        }
        if preempted {
            // Пришла новая заявка — дочитываем очередь до самой свежей.
            if let Some(job) = pending.take() {
                pending = drain_latest(&job_rx, job);
                if pending.is_none() {
                    return;
                }
            }
            continue;
        }

        let millis = started.elapsed().as_millis() as u64;
        if update_tx
            .send(Update::Finished { generation, millis })
            .is_err()
        {
            break;
        }
        notify();
    }
}

fn drain_latest(
    job_rx: &Receiver<(u64, Inputs)>,
    mut latest: (u64, Inputs),
) -> Option<(u64, Inputs)> {
    loop {
        match job_rx.try_recv() {
            Ok(job) => latest = job,
            Err(TryRecvError::Empty) => return Some(latest),
            Err(TryRecvError::Disconnected) => return None,
        }
    }
}

fn compute_surface(
    engine: &Engine,
    kind: SurfaceKind,
    inputs: Inputs,
    job_rx: &Receiver<(u64, Inputs)>,
) -> Step {
    let model = engine.model();
    let x_var = &model.variables[kind.x_var()];
    let y_var = &model.variables[kind.y_var()];
    let n = SURFACE_RESOLUTION;
    let mut values = Vec::with_capacity(n * n);
    let mut holes = 0usize;

    for iy in 0..n {
        let y = grid_value(n, y_var.min, y_var.max, iy);
        for ix in 0..n {
            let x = grid_value(n, x_var.min, x_var.max, ix);
            match engine.predict(kind.inputs_for(x, y, &inputs)) {
                Ok(Some(hours)) => values.push(hours),
                Ok(None) => {
                    // Ни одно правило не сработало: оставляем дырку в меше,
                    // а не подставляем выдуманное значение.
                    values.push(f64::NAN);
                    holes += 1;
                }
                Err(err) => {
                    return Step::Failed(format!(
                        "Ошибка нечёткого вывода на сетке поверхности: {err}"
                    ));
                }
            }
        }
        // Прерывание между строками: сетка считается ~10–40 мс.
        match job_rx.try_recv() {
            Ok(job) => return Step::Preempted(Some(job)),
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => return Step::Shutdown,
        }
    }

    Step::Data(SurfaceData {
        kind,
        nx: n,
        ny: n,
        values,
        holes,
    })
}
