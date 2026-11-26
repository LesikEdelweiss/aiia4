//! Тест фонового воркера: без GUI, с настоящим Scheme-ядром.
//!
//! Проверяет главное свойство очереди — новая заявка вытесняет старую,
//! а результаты приходят с номером актуального поколения.

use std::time::{Duration, Instant};

use aiia4::engine::Inputs;
use aiia4::worker::{Update, Worker, SURFACE_RESOLUTION};

fn wait_for<F>(worker: &Worker, timeout: Duration, mut predicate: F) -> Vec<Update>
where
    F: FnMut(&Update) -> bool,
{
    let deadline = Instant::now() + timeout;
    let mut seen = Vec::new();
    while Instant::now() < deadline {
        while let Some(update) = worker.try_recv() {
            let done = predicate(&update);
            seen.push(update);
            if done {
                return seen;
            }
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("воркер не ответил за {timeout:?}; получено {}", seen.len());
}

fn inputs(temperature: f64, humidity: f64, wind: f64) -> Inputs {
    Inputs {
        temperature,
        humidity,
        wind,
    }
}

#[test]
fn worker_preempts_and_reports_generation() {
    let mut worker = Worker::spawn(|| {});
    wait_for(&worker, Duration::from_secs(60), |update| {
        matches!(update, Update::Ready { .. })
    });

    // Две заявки подряд: вторая должна вытеснить первую.
    let first = worker.request(inputs(32.0, 20.0, 9.0));
    let second = worker.request(inputs(2.0, 92.0, 0.5));
    assert!(second > first);

    let updates = wait_for(&worker, Duration::from_secs(120), |update| {
        matches!(update, Update::Finished { generation, .. } if *generation == second)
    });

    // Сообщения старого поколения допустимы (их отфильтрует UI), но
    // поверхности актуального поколения должны прийти полностью.
    let mut fresh_surfaces = 0;
    for update in &updates {
        match update {
            Update::Surface { generation, data } => {
                assert!(*generation <= second, "поколение из будущего");
                assert_eq!(data.values.len(), SURFACE_RESOLUTION * SURFACE_RESOLUTION);
                assert!(data.values.iter().all(|value| value.is_finite()));
                if *generation == second {
                    fresh_surfaces += 1;
                }
            }
            Update::Inference { generation, result } => {
                assert!(*generation <= second);
                assert!(result.is_ok());
            }
            Update::Finished { generation, .. } => {
                assert_eq!(*generation, second, "финальное сообщение не для последней заявки");
            }
            _ => {}
        }
    }
    assert_eq!(fresh_surfaces, 3, "ожидались три поверхности последней заявки");
}

#[test]
fn worker_reports_fatal_for_broken_engine_is_not_triggered_by_valid_input() {
    // Проверяем, что штатная работа не порождает Fatal, и что после падения
    // канала воркер корректно завершает работу при drop.
    let mut worker = Worker::spawn(|| {});
    wait_for(&worker, Duration::from_secs(60), |update| {
        matches!(update, Update::Ready { .. })
    });
    let generation = worker.request(inputs(20.0, 50.0, 3.0));
    let updates = wait_for(&worker, Duration::from_secs(120), |update| {
        matches!(update, Update::Finished { generation: g, .. } if *g == generation)
    });
    assert!(
        !updates
            .iter()
            .any(|update| matches!(update, Update::Fatal(_))),
        "штатный расчёт не должен падать"
    );
    drop(worker); // join без зависания
}
