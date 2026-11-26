//! Мост Rust ↔ Scheme: контракт с `scheme/fuzzy.scm`.
//!
//! Вся нечёткая логика живёт в Scheme. Rust отвечает за:
//! * загрузку исходника (по одному top-level определению за `eval`, см.
//!   [`split_forms`] и комментарий в [`Engine::new`]);
//! * типизированное представление модели (`model`);
//! * декодирование и проверку ответа `infer` / `predict` / `term-curve`.

use std::fmt;

use scheme_rs::{
    env::TopLevelEnvironment,
    exceptions::Exception,
    lists::list_to_vec,
    proc::{ContBarrier, Procedure},
    runtime::Runtime,
    symbols::Symbol,
    value::Value,
};

/// Встроенный исходник Scheme-ядра.
pub const ENGINE_SRC: &str = include_str!("../scheme/fuzzy.scm");

/// Ожидаемая версия схемы дескриптора модели.
const SCHEMA_VERSION: f64 = 1.0;

/// Ошибки движка. Любая ошибка Scheme-стороны или нарушение протокола
/// превращается в `Err`, но никогда в результат «правила не сработали».
#[derive(Debug, Clone)]
pub enum EngineError {
    /// Ошибка интерпретатора Scheme (синтаксис, недопустимое значение, …).
    Scheme(String),
    /// Ответ Scheme не соответствует контракту (длины, типы, диапазоны).
    Protocol(String),
    /// Исходник Scheme не разобран (скобки, строки, комментарии).
    Source(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scheme(msg) => write!(f, "ошибка Scheme: {msg}"),
            Self::Protocol(msg) => write!(f, "нарушение протокола Rust↔Scheme: {msg}"),
            Self::Source(msg) => write!(f, "ошибка разбора Scheme-исходника: {msg}"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<Exception> for EngineError {
    fn from(value: Exception) -> Self {
        Self::Scheme(value.to_string())
    }
}

/// Оператор связи двух антецедентов правила.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    And,
    Or,
}

impl Op {
    pub fn label(self) -> &'static str {
        match self {
            Self::And => "И",
            Self::Or => "ИЛИ",
        }
    }
}

/// Лингвистическая переменная входов или выхода.
#[derive(Debug, Clone)]
pub struct Variable {
    /// Ключ из Scheme-модели (`temperature`, `drying-time`, …).
    pub key: String,
    pub min: f64,
    pub max: f64,
    /// Ключи термов в порядке индексов, на которые ссылаются правила.
    pub terms: Vec<String>,
}

impl Variable {
    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    pub fn label(&self) -> &'static str {
        variable_label(&self.key)
    }

    pub fn unit(&self) -> &'static str {
        variable_unit(&self.key)
    }

    pub fn term_label(&self, term: usize) -> String {
        self.terms
            .get(term)
            .map(|key| term_label(&self.key, key))
            .unwrap_or_else(|| "?".to_owned())
    }
}

/// Правило Мамдани: два антецедента и один выход.
#[derive(Debug, Clone)]
pub struct Rule {
    /// Отображаемый номер (R1 … R10).
    pub id: u32,
    pub op: Op,
    /// `(переменная, терм)` для первого и второго условия.
    pub lhs: (usize, usize),
    pub rhs: (usize, usize),
    /// Индекс терма выходной переменной.
    pub output_term: usize,
}

/// Дескриптор нечёткой модели, полученный из Scheme один раз при старте.
#[derive(Debug, Clone)]
pub struct Model {
    pub term_samples: usize,
    pub centroid_samples: usize,
    /// Входные переменные, затем выходная — в порядке индексов Scheme.
    pub variables: Vec<Variable>,
    pub rules: Vec<Rule>,
}

impl Model {
    pub fn output(&self) -> &Variable {
        self.variables.last().expect("модель без переменных")
    }

    pub fn output_index(&self) -> usize {
        self.variables.len() - 1
    }

    pub fn inputs(&self) -> &[Variable] {
        &self.variables[..self.variables.len() - 1]
    }

    pub fn rule(&self, index: usize) -> Option<&Rule> {
        self.rules.get(index)
    }
}

/// Категория прогноза: интерпретируется Scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Category {
    Fast,
    Moderate,
    Slow,
}

impl Category {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fast => "быстрое высыхание",
            Self::Moderate => "умеренное высыхание",
            Self::Slow => "длительное высыхание",
        }
    }
}

/// Код рекомендации из Scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recommendation {
    DryOutside,
    SunAndDraft,
    VentilateAndSpace,
}

impl Recommendation {
    pub fn text(self) -> &'static str {
        match self {
            Self::DryOutside => {
                "Условия благоприятные: можно сушить на открытом воздухе."
            }
            Self::SunAndDraft => {
                "Выберите солнечное место или место со сквозняком, чтобы ускорить высыхание."
            }
            Self::VentilateAndSpace => {
                "Выберите место с хорошей вентиляцией и увеличьте расстояние между вещами."
            }
        }
    }
}

/// Результат нечёткого вывода.
#[derive(Debug, Clone)]
pub struct Estimate {
    pub hours: f64,
    pub category: Category,
    pub recommendation: Recommendation,
}

/// Полный отчёт одного вывода.
#[derive(Debug, Clone)]
pub struct Inference {
    /// `None`, если ни одно правило не активировано.
    pub estimate: Option<Estimate>,
    /// Степени принадлежности входов: по вектору на каждую входную переменную.
    pub input_mu: Vec<Vec<f64>>,
    /// Силы правил в порядке модели (включая нулевые).
    pub firing: Vec<f64>,
    /// Агрегированная функция принадлежности выхода на сетке центроида.
    pub aggregate: Vec<f64>,
}

impl Inference {
    /// Правила с ненулевой силой: `(индекс правила, сила)`.
    pub fn active_rules(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.firing
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, w)| *w > 1e-4)
    }
}

/// Три входа модели.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Inputs {
    pub temperature: f64,
    pub humidity: f64,
    pub wind: f64,
}

impl Inputs {
    pub fn get(&self, variable: usize) -> f64 {
        match variable {
            0 => self.temperature,
            1 => self.humidity,
            2 => self.wind,
            other => panic!("нет входа с индексом {other}"),
        }
    }
}

/// Движок: рантайм, окружение и скомпилированные Scheme-процедуры.
pub struct Engine {
    /// Держим рантайм живым, пока живы процедуры.
    _runtime: Runtime,
    /// Держим окружение живым: процедуры ссылаются на его глобальные ячейки.
    _env: TopLevelEnvironment,
    infer: Procedure,
    predict: Procedure,
    term_curve: Procedure,
    model: Model,
}

impl Engine {
    /// Загружает Scheme-ядро и проверяет контракт.
    ///
    /// Исходник подаётся в интерпретатор **по одному top-level определению**:
    /// `scheme-rs` 0.2.0 молча обрывает разбор слишком длинного тела `eval`
    /// (проверено: часть определений после ~6 КБ просто не регистрируется,
    /// без ошибки). Загрузка по формам + самопроверка в конце исключают
    /// «тихую» потерю части модели.
    pub fn new() -> Result<Self, EngineError> {
        let runtime = Runtime::new();
        let env = TopLevelEnvironment::new_repl(&runtime);
        env.import("(library (rnrs))".parse().expect("корректный import set"))?;

        let forms = split_forms(ENGINE_SRC).map_err(EngineError::Source)?;
        if forms.is_empty() {
            return Err(EngineError::Source("исходник Scheme не разобран".into()));
        }
        for form in &forms {
            env.eval(false, form)?;
        }

        let lookup = |name: &str| -> Result<Procedure, EngineError> {
            let values = env.eval(false, name)?;
            values
                .first()
                .and_then(|v| v.cast_to_scheme_type::<Procedure>())
                .ok_or_else(|| EngineError::Protocol(format!("процедура `{name}` не найдена")))
        };

        let infer = lookup("infer")?;
        let predict = lookup("predict")?;
        let term_curve = lookup("term-curve")?;
        let model_proc = lookup("model")?;

        let raw_model = call(&model_proc, &[])?;
        let model = decode_model(&raw_model)?;

        let engine = Self {
            _runtime: runtime,
            _env: env,
            infer,
            predict,
            term_curve,
            model,
        };
        engine.self_check()?;
        Ok(engine)
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Полный нечёткий вывод; входы должны быть в диапазонах модели.
    pub fn infer(&self, inputs: Inputs) -> Result<Inference, EngineError> {
        let args = [
            Value::from(inputs.temperature),
            Value::from(inputs.humidity),
            Value::from(inputs.wind),
        ];
        let raw = call(&self.infer, &args)?;
        self.decode_inference(&raw)
    }

    /// Быстрый путь для поверхностей: часы или `None`, если правила не сработали.
    pub fn predict(&self, inputs: Inputs) -> Result<Option<f64>, EngineError> {
        let args = [
            Value::from(inputs.temperature),
            Value::from(inputs.humidity),
            Value::from(inputs.wind),
        ];
        let raw = call(&self.predict, &args)?;
        if !bool::from(raw.clone()) {
            return Ok(None);
        }
        let hours = as_f64(&raw)?;
        let output = self.model.output();
        if !(output.min..=output.max).contains(&hours) {
            return Err(EngineError::Protocol(format!(
                "predict вернул {hours}, что вне диапазона выхода [{}, {}]",
                output.min, output.max
            )));
        }
        Ok(Some(hours))
    }

    /// Кривая принадлежности терма: `term_samples` точек на `[min, max]`.
    pub fn term_curve(&self, variable: usize, term: usize) -> Result<Vec<f64>, EngineError> {
        let args = [Value::from(variable as u64), Value::from(term as u64)];
        let raw = call(&self.term_curve, &args)?;
        let items = as_list(&raw)?;
        let expected = self.model.term_samples;
        if items.len() != expected {
            return Err(EngineError::Protocol(format!(
                "term-curve вернул {} точек вместо {expected}",
                items.len()
            )));
        }
        items.iter().map(|v| check_unit(as_f64(v)?)).collect()
    }

    /// Проверка, что загруженная модель отвечает согласованно.
    fn self_check(&self) -> Result<(), EngineError> {
        let sample = Inputs {
            temperature: 20.0,
            humidity: 50.0,
            wind: 3.0,
        };
        let inference = self.infer(sample)?;
        if inference.estimate.is_none() {
            return Err(EngineError::Protocol(
                "самопроверка: при 20 °C / 50 % / 3 м/с нет активных правил".into(),
            ));
        }
        let curve = self.term_curve(0, 0)?;
        if curve.iter().all(|v| *v == 0.0) {
            return Err(EngineError::Protocol(
                "самопроверка: кривая терма пуста".into(),
            ));
        }
        Ok(())
    }

    fn decode_inference(&self, value: &Value) -> Result<Inference, EngineError> {
        let model = &self.model;
        let items = as_list(value)?;
        let input_terms: usize = model.inputs().iter().map(Variable::term_count).sum();
        let expected = 4 + input_terms + model.rules.len() + model.centroid_samples;
        if items.len() != expected {
            return Err(EngineError::Protocol(format!(
                "infer вернул {} значений вместо {expected}",
                items.len()
            )));
        }

        let status = as_f64(&items[0])?;
        let hours = as_f64(&items[1])?;
        let category_code = as_f64(&items[2])?;
        let recommendation_code = as_f64(&items[3])?;

        let estimate = match status {
            0.0 => None,
            1.0 => {
                let category = match category_code {
                    1.0 => Category::Fast,
                    2.0 => Category::Moderate,
                    3.0 => Category::Slow,
                    other => {
                        return Err(EngineError::Protocol(format!(
                            "неизвестная категория {other}"
                        )));
                    }
                };
                let recommendation = match recommendation_code {
                    1.0 => Recommendation::DryOutside,
                    2.0 => Recommendation::SunAndDraft,
                    3.0 => Recommendation::VentilateAndSpace,
                    other => {
                        return Err(EngineError::Protocol(format!(
                            "неизвестная рекомендация {other}"
                        )));
                    }
                };
                if !(model.output().min..=model.output().max).contains(&hours) {
                    return Err(EngineError::Protocol(format!(
                        "время высыхания {hours} вне диапазона выхода"
                    )));
                }
                Some(Estimate {
                    hours,
                    category,
                    recommendation,
                })
            }
            other => {
                return Err(EngineError::Protocol(format!(
                    "неизвестный статус вывода {other}"
                )));
            }
        };

        let mut offset = 4;
        let mut input_mu = Vec::with_capacity(model.inputs().len());
        for variable in model.inputs() {
            let n = variable.term_count();
            let mut row = Vec::with_capacity(n);
            for item in &items[offset..offset + n] {
                row.push(check_unit(as_f64(item)?)?);
            }
            offset += n;
            input_mu.push(row);
        }

        let mut firing = Vec::with_capacity(model.rules.len());
        for item in &items[offset..offset + model.rules.len()] {
            firing.push(check_unit(as_f64(item)?)?);
        }
        offset += model.rules.len();

        let mut aggregate = Vec::with_capacity(model.centroid_samples);
        for item in &items[offset..offset + model.centroid_samples] {
            aggregate.push(check_unit(as_f64(item)?)?);
        }

        Ok(Inference {
            estimate,
            input_mu,
            firing,
            aggregate,
        })
    }
}

/// Декодирует `(model)` из Scheme.
fn decode_model(value: &Value) -> Result<Model, EngineError> {
    let fields = as_list(value)?;
    if fields.len() != 5 {
        return Err(EngineError::Protocol(format!(
            "model: {} полей вместо 5",
            fields.len()
        )));
    }
    let schema = as_f64(&fields[0])?;
    if schema != SCHEMA_VERSION {
        return Err(EngineError::Protocol(format!(
            "несовместимая версия схемы {schema}"
        )));
    }
    let term_samples = as_count(&fields[1], "term_samples")?;
    let centroid_samples = as_count(&fields[2], "centroid_samples")?;
    if term_samples < 2 || centroid_samples < 2 {
        return Err(EngineError::Protocol("слишком короткие сетки".into()));
    }

    let mut variables = Vec::new();
    for raw in as_list(&fields[3])? {
        let parts = as_list(&raw)?;
        if parts.len() != 4 {
            return Err(EngineError::Protocol("model: переменная не из 4 полей".into()));
        }
        let key = as_symbol(&parts[0])?;
        let min = as_f64(&parts[1])?;
        let max = as_f64(&parts[2])?;
        if max <= min {
            return Err(EngineError::Protocol(format!(
                "переменная {key}: пустой диапазон"
            )));
        }
        let mut terms = Vec::new();
        for term in as_list(&parts[3])? {
            terms.push(as_symbol(&term)?);
        }
        if terms.is_empty() {
            return Err(EngineError::Protocol(format!(
                "переменная {key}: нет термов"
            )));
        }
        variables.push(Variable {
            key,
            min,
            max,
            terms,
        });
    }
    if variables.len() < 2 {
        return Err(EngineError::Protocol(
            "model: нужна хотя бы одна входная и одна выходная переменная".into(),
        ));
    }

    let input_count = variables.len() - 1;
    let term_counts: Vec<usize> = variables.iter().map(Variable::term_count).collect();

    let mut rules = Vec::new();
    for raw in as_list(&fields[4])? {
        let parts = as_list(&raw)?;
        if parts.len() != 5 {
            return Err(EngineError::Protocol("model: правило не из 5 полей".into()));
        }
        let id = as_f64(&parts[0])? as u32;
        let op = match as_symbol(&parts[1])?.as_str() {
            "and" => Op::And,
            "or" => Op::Or,
            other => {
                return Err(EngineError::Protocol(format!(
                    "правило R{id}: неизвестный оператор {other}"
                )));
            }
        };
        let lhs = as_antecedent(&parts[2], &term_counts, input_count, id)?;
        let rhs = as_antecedent(&parts[3], &term_counts, input_count, id)?;
        let output_term = as_index(&parts[4], term_counts[variables.len() - 1], id)?;
        rules.push(Rule {
            id,
            op,
            lhs,
            rhs,
            output_term,
        });
    }
    if rules.is_empty() {
        return Err(EngineError::Protocol("model: нет правил".into()));
    }

    Ok(Model {
        term_samples,
        centroid_samples,
        variables,
        rules,
    })
}

fn as_antecedent(
    value: &Value,
    term_counts: &[usize],
    input_count: usize,
    rule: u32,
) -> Result<(usize, usize), EngineError> {
    let parts = as_list(value)?;
    if parts.len() != 2 {
        return Err(EngineError::Protocol(format!(
            "правило R{rule}: антецедент не из 2 полей"
        )));
    }
    let variable = as_f64(&parts[0])? as usize;
    if variable >= input_count {
        return Err(EngineError::Protocol(format!(
            "правило R{rule}: переменная {variable} не входная"
        )));
    }
    let term = as_index(&parts[1], term_counts[variable], rule)?;
    Ok((variable, term))
}

fn as_index(value: &Value, bound: usize, rule: u32) -> Result<usize, EngineError> {
    let raw = as_f64(value)?;
    if raw < 0.0 || raw.fract() != 0.0 || raw as usize >= bound {
        return Err(EngineError::Protocol(format!(
            "правило R{rule}: индекс терма {raw} вне 0..{bound}"
        )));
    }
    Ok(raw as usize)
}

fn as_count(value: &Value, field: &str) -> Result<usize, EngineError> {
    let raw = as_f64(value)?;
    if raw < 1.0 || raw.fract() != 0.0 || raw > 100_000.0 {
        return Err(EngineError::Protocol(format!(
            "model: некорректное значение {field} = {raw}"
        )));
    }
    Ok(raw as usize)
}

fn check_unit(value: f64) -> Result<f64, EngineError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(EngineError::Protocol(format!(
            "степень принадлежности {value} вне [0, 1]"
        )))
    }
}

fn call(proc: &Procedure, args: &[Value]) -> Result<Value, EngineError> {
    let mut values = proc.call(args, &mut ContBarrier::new())?;
    if values.len() != 1 {
        return Err(EngineError::Protocol(format!(
            "ожидалось одно возвращаемое значение, получено {}",
            values.len()
        )));
    }
    Ok(values.remove(0))
}

fn as_list(value: &Value) -> Result<Vec<Value>, EngineError> {
    let mut items = Vec::new();
    list_to_vec(value, &mut items);
    Ok(items)
}

fn as_f64(value: &Value) -> Result<f64, EngineError> {
    f64::try_from(value).map_err(|e: Exception| EngineError::Scheme(e.to_string()))
}

fn as_symbol(value: &Value) -> Result<String, EngineError> {
    let symbol = Symbol::try_from(value).map_err(|e: Exception| EngineError::Scheme(e.to_string()))?;
    Ok(symbol.to_string())
}

/// Разбивает исходник на top-level формы с учётом строк, комментариев
/// (`;`, вложенных `#| |#`) и символьных литералов (`#\(`).
///
/// Нужен из-за ограничения `scheme-rs` на длину тела `eval`: длинный файл,
/// поданный одним куском, обрывается молча (см. [`Engine::new`]).
pub fn split_forms(src: &str) -> Result<Vec<String>, String> {
    let chars: Vec<(usize, char)> = src.char_indices().collect();
    let mut forms = Vec::new();
    let mut depth: i32 = 0;
    let mut start: Option<usize> = None;
    let mut i = 0usize;
    let mut in_line_comment = false;
    let mut in_string = false;
    let mut block_depth = 0usize;

    while i < chars.len() {
        let (offset, ch) = chars[i];
        if in_line_comment {
            in_line_comment = ch != '\n';
            i += 1;
            continue;
        }
        if block_depth > 0 {
            if ch == '#' && chars.get(i + 1).map(|(_, c)| *c) == Some('|') {
                block_depth += 1;
                i += 2;
                continue;
            }
            if ch == '|' && chars.get(i + 1).map(|(_, c)| *c) == Some('#') {
                block_depth -= 1;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if in_string {
            match ch {
                '\\' => i += 2,
                '"' => {
                    in_string = false;
                    i += 1;
                }
                _ => i += 1,
            }
            continue;
        }
        match ch {
            ';' => {
                in_line_comment = true;
                i += 1;
            }
            '"' => {
                in_string = true;
                i += 1;
            }
            '#' => {
                if chars.get(i + 1).map(|(_, c)| *c) == Some('|') {
                    block_depth = 1;
                    i += 2;
                } else if chars.get(i + 1).map(|(_, c)| *c) == Some('\\') {
                    // #\( или #\x41 — не считаем скобку внутри литерала.
                    i += 2;
                    if chars.get(i).map(|(_, c)| *c) == Some('x') {
                        i += 1;
                        while chars.get(i).map(|(_, c)| c.is_ascii_hexdigit()) == Some(true) {
                            i += 1;
                        }
                    } else if chars.get(i).is_some() {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            '(' => {
                if depth == 0 {
                    start = Some(offset);
                }
                depth += 1;
                i += 1;
            }
            ')' => {
                depth -= 1;
                if depth < 0 {
                    return Err(format!(
                        "лишняя закрывающая скобка на позиции {}",
                        offset
                    ));
                }
                i += 1;
                if depth == 0
                    && let Some(begin) = start.take()
                {
                    forms.push(src[begin..chars[i - 1].0 + 1].to_string());
                }
            }
            _ => i += 1,
        }
    }

    if in_string {
        return Err("незакрытая строковая константа".into());
    }
    if block_depth > 0 {
        return Err("незакрытый блочный комментарий #|".into());
    }
    if depth != 0 {
        return Err(format!("несбалансированные скобки: глубина {depth} в конце файла"));
    }
    Ok(forms)
}

/// Русская подпись переменной.
pub fn variable_label(key: &str) -> &'static str {
    match key {
        "temperature" => "Температура",
        "humidity" => "Влажность",
        "wind" => "Скорость ветра",
        "drying-time" => "Время высыхания",
        _ => "Переменная",
    }
}

/// Единицы измерения переменной.
pub fn variable_unit(key: &str) -> &'static str {
    match key {
        "temperature" => "°C",
        "humidity" => "%",
        "wind" => "м/с",
        "drying-time" => "ч",
        _ => "",
    }
}

/// Русская подпись терма в контексте переменной.
pub fn term_label(variable: &str, term: &str) -> String {
    let label = match (variable, term) {
        ("drying-time", "low") | ("drying-time", "short") => "короткое",
        ("drying-time", "medium") => "среднее",
        ("drying-time", "high") | ("drying-time", "long") => "длительное",
        ("wind", "low") | ("wind", "weak") => "слабый",
        ("wind", "medium") | ("wind", "moderate") => "умеренный",
        ("wind", "high") | ("wind", "strong") => "сильный",
        (_, "low") => "низкая",
        (_, "medium") => "средняя",
        (_, "high") => "высокая",
        (_, other) => other,
    };
    label.to_owned()
}

/// Сетка значения по индексу: равномерная, включая границы.
pub fn grid_value(count: usize, min: f64, max: f64, index: usize) -> f64 {
    if count <= 1 {
        min
    } else {
        min + (max - min) * (index as f64) / ((count - 1) as f64)
    }
}
