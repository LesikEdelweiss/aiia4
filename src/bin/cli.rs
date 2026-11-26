//! Консольный прогон модели — удобно для тестовых сценариев и проверки
//! без графического интерфейса.
//!
//! ```text
//! cargo run --bin aiia4-cli -- 20 50 3
//! cargo run --bin aiia4-cli -- --scenarios
//! ```

use std::process::ExitCode;

use aiia4::engine::{Engine, Inputs};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();

    let engine = match Engine::new() {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("Не удалось загрузить модель: {error}");
            return ExitCode::FAILURE;
        }
    };

    if args.iter().any(|arg| arg == "--scenarios") {
        run_scenarios(&engine);
        return ExitCode::SUCCESS;
    }

    if args.iter().any(|arg| arg == "--bench") {
        bench(&engine);
        return ExitCode::SUCCESS;
    }

    let parsed: Result<Vec<f64>, _> = args.iter().map(|arg| arg.parse::<f64>()).collect();
    let values: Vec<f64> = match parsed {
        Ok(values) if values.len() == 3 => values,
        _ => {
            eprintln!("Использование: aiia4-cli <температура> <влажность> <ветер>");
            eprintln!("             aiia4-cli --scenarios");
            return ExitCode::FAILURE;
        }
    };

    let inputs = Inputs {
        temperature: values[0],
        humidity: values[1],
        wind: values[2],
    };
    if report(&engine, inputs) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// Печатает результат; `false` — если вывод завершился ошибкой.
fn report(engine: &Engine, inputs: Inputs) -> bool {
    let model = engine.model();
    println!(
        "Вход: {:.1} °C, {:.1} %, {:.1} м/с",
        inputs.temperature, inputs.humidity, inputs.wind
    );

    let mut ok = true;
    match engine.infer(inputs) {
        Ok(inference) => {
            for (index, variable) in model.inputs().iter().enumerate() {
                let mus: Vec<String> = inference.input_mu[index]
                    .iter()
                    .enumerate()
                    .map(|(term, mu)| format!("{}={mu:.2}", variable.term_label(term)))
                    .collect();
                println!("  μ({}): {}", variable.label(), mus.join(", "));
            }
            let mut active: Vec<String> = Vec::new();
            for (index, strength) in inference.active_rules() {
                let rule = &model.rules[index];
                let lhs = &model.variables[rule.lhs.0];
                let rhs = &model.variables[rule.rhs.0];
                active.push(format!(
                    "R{} [{:.2}] {} «{}» {} {} «{}» -> «{}»",
                    rule.id,
                    strength,
                    lhs.label(),
                    lhs.term_label(rule.lhs.1),
                    rule.op.label(),
                    rhs.label().to_lowercase(),
                    rhs.term_label(rule.rhs.1),
                    model.output().term_label(rule.output_term)
                ));
            }
            match &inference.estimate {
                Some(estimate) => {
                    println!("Время высыхания: {:.2} ч", estimate.hours);
                    println!("Категория: {}", estimate.category.label());
                    println!("Рекомендация: {}", estimate.recommendation.text());
                }
                None => {
                    println!("Ни одно правило не активировано.");
                    ok = false;
                }
            }
            println!("Активные правила ({}):", active.len());
            for line in active {
                println!("  {line}");
            }
        }
        Err(error) => {
            eprintln!("Ошибка вывода: {error}");
            ok = false;
        }
    }
    ok
}

fn run_scenarios(engine: &Engine) {
    let scenarios = [
        ("Тёплый сухой ветреный день", Inputs { temperature: 32.0, humidity: 20.0, wind: 9.0 }),
        ("Средние условия", Inputs { temperature: 17.0, humidity: 55.0, wind: 5.0 }),
        ("Холодно, сыро, без ветра", Inputs { temperature: 2.0, humidity: 92.0, wind: 0.5 }),
    ];
    for (name, inputs) in scenarios {
        println!("=== {name} ===");
        report(engine, inputs);
        println!();
    }
}

/// Замер стоимости полного пересчёта трёх 3D-поверхностей (40×40 каждая).
fn bench(engine: &Engine) {
    use aiia4::worker::SurfaceKind;
    use std::time::Instant;

    let inputs = Inputs {
        temperature: 20.0,
        humidity: 50.0,
        wind: 3.0,
    };
    let model = engine.model();
    let grid = 40usize;

    for kind in SurfaceKind::ALL {
        let x = &model.variables[kind.x_var()];
        let y = &model.variables[kind.y_var()];
        let started = Instant::now();
        let mut defined = 0usize;
        for iy in 0..grid {
            let yv = y.min + (y.max - y.min) * (iy as f64) / ((grid - 1) as f64);
            for ix in 0..grid {
                let xv = x.min + (x.max - x.min) * (ix as f64) / ((grid - 1) as f64);
                if engine
                    .predict(kind.inputs_for(xv, yv, &inputs))
                    .expect("вывод без ошибок")
                    .is_some()
                {
                    defined += 1;
                }
            }
        }
        println!(
            "{:?}: {:.1} мс, {defined}/{} ячеек определено",
            kind,
            started.elapsed().as_secs_f64() * 1000.0,
            grid * grid
        );
    }
}
