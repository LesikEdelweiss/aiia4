//! Интеграционные тесты нечёткого ядра: Rust вызывает настоящий Scheme-код.

use aiia4::engine::{Category, Engine, Inputs, Op, Recommendation};

fn engine() -> Engine {
    Engine::new().expect("Scheme-ядро должно загружаться")
}

fn inputs(temperature: f64, humidity: f64, wind: f64) -> Inputs {
    Inputs {
        temperature,
        humidity,
        wind,
    }
}

#[test]
fn model_matches_specification() {
    let engine = engine();
    let model = engine.model();

    assert_eq!(model.inputs().len(), 3, "три входные переменные");
    assert_eq!(model.variables.len(), 4, "три входа + выход");
    assert!(model.rules.len() >= 9, "по заданию не менее 9 правил");

    let temperature = &model.variables[0];
    assert_eq!(temperature.key, "temperature");
    assert_eq!(temperature.terms.len(), 3);

    let humidity = &model.variables[1];
    assert_eq!(humidity.terms.len(), 3, "влажность: низкая/средняя/высокая");

    let wind = &model.variables[2];
    assert_eq!(wind.terms.len(), 3);

    let output = model.output();
    assert_eq!(output.key, "drying-time");
    assert_eq!(output.min, 0.5);
    assert_eq!(output.max, 24.0);
    assert!(model.rules.iter().any(|r| r.op == Op::Or), "есть правило с ИЛИ");
    assert!(
        model.rules.iter().any(|r| r.op == Op::And),
        "есть правило с И"
    );
}

#[test]
fn warm_dry_windy_dries_fast() {
    let engine = engine();
    let inference = engine
        .infer(inputs(32.0, 20.0, 9.0))
        .expect("вывод без ошибок");
    let estimate = inference.estimate.expect("правила активированы");

    assert!(estimate.hours < 4.0, "ожидалось быстро, получено {}", estimate.hours);
    assert_eq!(estimate.category, Category::Fast);
    assert_eq!(estimate.recommendation, Recommendation::DryOutside);
}

#[test]
fn midrange_conditions_are_moderate() {
    let engine = engine();
    let inference = engine
        .infer(inputs(17.0, 55.0, 5.0))
        .expect("вывод без ошибок");
    let estimate = inference.estimate.expect("правила активированы");

    assert!(
        (4.0..10.0).contains(&estimate.hours),
        "ожидалось умеренное время, получено {}",
        estimate.hours
    );
    assert_eq!(estimate.category, Category::Moderate);
}

#[test]
fn cold_humid_calm_dries_slowly() {
    let engine = engine();
    let inference = engine
        .infer(inputs(2.0, 92.0, 0.5))
        .expect("вывод без ошибок");
    let estimate = inference.estimate.expect("правила активированы");

    assert!(estimate.hours >= 10.0, "ожидалось долго, получено {}", estimate.hours);
    assert_eq!(estimate.category, Category::Slow);
    assert_eq!(estimate.recommendation, Recommendation::VentilateAndSpace);
}

#[test]
fn firing_strengths_and_aggregate_are_consistent() {
    let engine = engine();
    let model = engine.model();
    let inference = engine.infer(inputs(24.0, 45.0, 4.0)).unwrap();

    assert_eq!(inference.firing.len(), model.rules.len());
    assert_eq!(inference.aggregate.len(), model.centroid_samples);
    assert_eq!(inference.input_mu.len(), 3);
    for row in &inference.input_mu {
        assert!(row.iter().all(|mu| (0.0..=1.0).contains(mu)));
    }

    // Пик агрегированного множества не может быть больше силы самого
    // сильного правила (max-min агрегация).
    let max_fire = inference.firing.iter().cloned().fold(0.0, f64::max);
    let max_agg = inference.aggregate.iter().cloned().fold(0.0, f64::max);
    assert!(max_fire > 0.0);
    assert!((max_agg - max_fire).abs() < 1e-9, "{max_agg} vs {max_fire}");

    // Центроид независимо пересчитываем по опубликованной кривой.
    let hours = inference.estimate.as_ref().unwrap().hours;
    let (mut num, mut den) = (0.0, 0.0);
    for (i, mu) in inference.aggregate.iter().enumerate() {
        let d = aiia4::engine::grid_value(
            model.centroid_samples,
            model.output().min,
            model.output().max,
            i,
        );
        num += d * mu;
        den += mu;
    }
    assert!((num / den - hours).abs() < 1e-6, "центроид не сходится: {hours}");
}

#[test]
fn predict_matches_infer() {
    let engine = engine();
    let samples = [
        inputs(-5.0, 0.0, 0.0),
        inputs(40.0, 100.0, 15.0),
        inputs(12.5, 37.0, 2.5),
        inputs(28.0, 70.0, 11.0),
    ];
    for sample in samples {
        let full = engine.infer(sample).unwrap().estimate.unwrap().hours;
        let fast = engine.predict(sample).unwrap().expect("правила есть");
        assert!((full - fast).abs() < 1e-9, "{sample:?}: {full} vs {fast}");
    }
}

#[test]
fn term_curves_are_plausible() {
    let engine = engine();
    let model = engine.model();
    for vi in 0..model.variables.len() {
        for ti in 0..model.variables[vi].term_count() {
            let curve = engine.term_curve(vi, ti).unwrap();
            assert_eq!(curve.len(), model.term_samples);
            assert!(
                curve.iter().any(|mu| *mu > 0.99),
                "терм {}:{} нигде не достигает 1",
                model.variables[vi].key,
                model.variables[vi].terms[ti]
            );
            assert!(curve.iter().all(|mu| (0.0..=1.0).contains(mu)));
        }
    }
}

#[test]
fn out_of_range_inputs_are_rejected() {
    let engine = engine();
    assert!(engine.infer(inputs(100.0, 50.0, 3.0)).is_err());
    assert!(engine.infer(inputs(20.0, -1.0, 3.0)).is_err());
    assert!(engine.predict(inputs(20.0, 50.0, 99.0)).is_err());
}

#[test]
fn split_forms_ignores_parens_in_strings_and_comments() {
    let source = r#"
;; комментарий с ( скобкой
(define a "(not a paren")
#| блочный ( комментарий #| вложенный |# всё ещё комментарий |#
(define (f x)
  (if (> x 0) (+ x 1) (- x 1)))
"#;
    let forms = aiia4::engine::split_forms(source).expect("исходник корректен");
    assert_eq!(forms.len(), 2, "{forms:#?}");
    assert!(forms[0].starts_with("(define a"));
    assert!(forms[1].starts_with("(define (f x)"));
}

#[test]
fn overlapping_terms_give_two_memberships() {
    // 14 °C одновременно «низкая» (0.1) и «средняя» (0.72): значение
    // принадлежит нескольким лингвистическим термам с разной степенью.
    let engine = engine();
    let inference = engine.infer(inputs(14.0, 50.0, 5.0)).unwrap();
    let active = inference.input_mu[0].iter().filter(|mu| **mu > 0.0).count();
    assert!(active >= 2, "ожидалось перекрытие термов, μ = {:?}", inference.input_mu[0]);
}

#[test]
fn split_forms_rejects_malformed_source() {
    // Скобки, строка и комментарий: молча «проглатывать» хвост файла нельзя —
    // именно так терялись определения в scheme-rs.
    assert!(aiia4::engine::split_forms("(define a 1").is_err());
    assert!(aiia4::engine::split_forms("(define a 1))").is_err());
    assert!(aiia4::engine::split_forms("(define a \"unterminated)").is_err());
    assert!(aiia4::engine::split_forms("#| open comment (define a 1)").is_err());
    assert!(aiia4::engine::split_forms("(define a #\\( )").is_ok());
}

// --- Независимая реализация функций принадлежности для проверки математики ---

fn tri(a: f64, b: f64, c: f64, x: f64) -> f64 {
    if x <= a {
        0.0
    } else if x <= b {
        (x - a) / (b - a)
    } else if x <= c {
        (c - x) / (c - b)
    } else {
        0.0
    }
}

fn trap(a: f64, b: f64, c: f64, d: f64, x: f64) -> f64 {
    if x < a {
        0.0
    } else if x < b {
        if a == b { 1.0 } else { (x - a) / (b - a) }
    } else if x <= c {
        1.0
    } else if x < d {
        if c == d { 0.0 } else { (d - x) / (d - c) }
    } else {
        0.0
    }
}

fn mu_short(d: f64) -> f64 {
    trap(0.5, 0.5, 3.5, 7.0, d)
}
fn mu_medium(d: f64) -> f64 {
    tri(3.5, 9.0, 15.0, d)
}
fn mu_long(d: f64) -> f64 {
    trap(12.0, 17.0, 24.0, 24.0, d)
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, context: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{context}: получено {actual}, ожидалось {expected}"
    );
}

#[test]
fn firing_strengths_match_hand_calculation() {
    // 14 °C / 50 % / 5 м/с:
    //   μT = (0.10, 0.72, 0.00), μH = (0.00, 0.80, 0.00), μW = (0.00, 0.75, 0.00)
    //   R4 = min(0.72, 0.80) = 0.72, R8 = min(0.72, 0.75) = 0.72,
    //   R12 = min(0.10, 0.80) = 0.10, остальные — нули.
    let engine = engine();
    let inference = engine.infer(inputs(14.0, 50.0, 5.0)).unwrap();

    assert_close(inference.input_mu[0][0], 0.10, 1e-12, "μT низкая");
    assert_close(inference.input_mu[0][1], 0.72, 1e-12, "μT средняя");
    assert_close(inference.input_mu[1][1], 0.80, 1e-12, "μH средняя");
    assert_close(inference.input_mu[2][1], 0.75, 1e-12, "μW умеренный");

    let expected = [0.0, 0.0, 0.0, 0.72, 0.0, 0.0, 0.0, 0.72, 0.0, 0.0, 0.0, 0.10];
    assert_eq!(inference.firing.len(), expected.len());
    for (index, want) in expected.iter().enumerate() {
        assert_close(
            inference.firing[index],
            *want,
            1e-12,
            &format!("сила правила R{}", index + 1),
        );
    }
}

#[test]
fn aggregation_matches_independent_max_min() {
    // Отсечения по термам: короткое = 0, среднее = 0.72, длительное = 0.10.
    let engine = engine();
    let model = engine.model();
    let inference = engine.infer(inputs(14.0, 50.0, 5.0)).unwrap();

    let mut num = 0.0;
    let mut den = 0.0;
    for (index, published) in inference.aggregate.iter().enumerate() {
        let d = aiia4::engine::grid_value(
            model.centroid_samples,
            model.output().min,
            model.output().max,
            index,
        );
        let expected = (0.72_f64.min(mu_medium(d)))
            .max(0.10_f64.min(mu_long(d)))
            .max(0.0_f64.min(mu_short(d)));
        assert_close(*published, expected, 1e-12, &format!("агрегация в точке {d}"));
        num += d * expected;
        den += expected;
    }

    let hours = inference.estimate.unwrap().hours;
    assert_close(hours, num / den, 1e-9, "центроид по независимой агрегации");
}

#[test]
fn extreme_inputs_are_defined_and_bounded() {
    let engine = engine();
    let model = engine.model();
    let corners = [
        inputs(-5.0, 0.0, 0.0),
        inputs(-5.0, 100.0, 15.0),
        inputs(40.0, 0.0, 15.0),
        inputs(40.0, 100.0, 0.0),
        inputs(40.0, 50.0, 0.0),
        inputs(-5.0, 50.0, 7.5),
    ];
    for sample in corners {
        let inference = engine.infer(sample).unwrap();
        let estimate = inference
            .estimate
            .unwrap_or_else(|| panic!("{sample:?}: ни одно правило не сработало"));
        assert!(
            (model.output().min..=model.output().max).contains(&estimate.hours),
            "{sample:?}: {hours} вне диапазона",
            hours = estimate.hours
        );
        let fast = engine.predict(sample).unwrap().unwrap();
        assert_close(fast, estimate.hours, 1e-9, "predict vs infer на краю диапазона");
    }
}
