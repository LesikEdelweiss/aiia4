;;; fuzzy.scm -- нечёткая модель Мамдани для оценки времени высыхания белья.
;;;
;;; Весь нечёткий вывод (термы, функции принадлежности, база правил,
;;; фаззификация, активация, агрегация, дефаззификация центроидом и
;;; лингвистическая интерпретация) реализован здесь, на Scheme.
;;; Rust-интерфейс только передаёт входные значения и отображает результат.
;;;
;;; Контракт (см. docs/task.md):
;;;   (model)                -> дескриптор модели для UI
;;;   (term-curve var term)  -> term-samples степеней принадлежности терма
;;;   (infer t h w)          -> плоский список диагностики (см. ниже)
;;;   (predict t h w)        -> часы (real) или #f, если правила не сработали

;;; ---------------------------------------------------------------------------
;;; Вспомогательные процедуры
;;; ---------------------------------------------------------------------------

(define (iota n)
  (let loop ((i (- n 1)) (acc '()))
    (if (< i 0) acc (loop (- i 1) (cons i acc)))))

;; В scheme-rs `append` принимает ровно два аргумента, поэтому сворачиваем сами.
(define (concat lists)
  (if (null? lists)
      '()
      (append (car lists) (concat (cdr lists)))))

;;; ---------------------------------------------------------------------------
;;; Функции принадлежности
;;; ---------------------------------------------------------------------------

;; Трапеция: 0 -> 1 на [b, c] -> 0; плечи a = b и c = d.
(define (trapezoid a b c d)
  (lambda (x)
    (cond ((< x a) 0.0)
          ((< x b) (if (= a b) 1.0 (/ (- x a) (- b a))))
          ((<= x c) 1.0)
          ((< x d) (if (= c d) 0.0 (/ (- d x) (- d c))))
          (else 0.0))))

;; Треугольник: 0 -> 1 в b -> 0.
(define (triangle a b c)
  (lambda (x)
    (cond ((<= x a) 0.0)
          ((<= x b) (if (= a b) 1.0 (/ (- x a) (- b a))))
          ((<= x c) (if (= b c) 1.0 (/ (- c x) (- c b))))
          (else 0.0))))

(define (make-mf spec)
  (case (car spec)
    ((trap) (apply trapezoid (cdr spec)))
    ((tri) (apply triangle (cdr spec)))
    (else (error "make-mf: неизвестный тип функции принадлежности" spec))))

;;; ---------------------------------------------------------------------------
;;; Модель: единственный источник истины о диапазонах, термах и правилах
;;; ---------------------------------------------------------------------------

(define model-spec
  '((temperature -5.0 40.0
                 ((low (trap -5.0 -5.0 5.0 15.0))
                  (medium (tri 5.0 17.5 30.0))
                  (high (trap 20.0 30.0 40.0 40.0))))
    (humidity 0.0 100.0
              ((low (trap 0.0 0.0 30.0 50.0))
               (medium (tri 30.0 55.0 80.0))
               (high (trap 60.0 80.0 100.0 100.0))))
    (wind 0.0 15.0
          ((weak (trap 0.0 0.0 2.0 5.0))
           (moderate (tri 2.0 6.0 10.0))
           (strong (trap 7.0 11.0 15.0 15.0))))
    (drying-time 0.5 24.0
                 ((short (trap 0.5 0.5 3.5 7.0))
                  (medium (tri 3.5 9.0 15.0))
                  (long (trap 12.0 17.0 24.0 24.0))))))

;; Правило: (номер оператор (переменная терм) (переменная терм) терм-выхода)
;; Переменные: 0 = temperature, 1 = humidity, 2 = wind, 3 = drying-time.
(define rule-spec
  '((1 and (0 2) (1 0) 0)    ; высокая T и низкая H -> короткое
    (2 and (0 0) (1 2) 2)    ; низкая T и высокая H -> длительное
    (3 and (2 2) (1 0) 0)    ; сильный ветер и низкая H -> короткое
    (4 and (0 1) (1 1) 1)    ; средняя T и средняя H -> среднее
    (5 and (0 2) (2 2) 0)    ; высокая T и сильный ветер -> короткое
    (6 and (0 0) (2 0) 2)    ; низкая T и слабый ветер -> длительное
    (7 and (1 2) (2 0) 2)    ; высокая H и слабый ветер -> длительное
    (8 and (0 1) (2 1) 1)    ; средняя T и умеренный ветер -> среднее
    (9 and (0 2) (1 2) 1)    ; высокая T и высокая H -> среднее
    (10 or (1 0) (2 2) 0)    ; низкая H или сильный ветер -> короткое
    (11 and (0 2) (1 1) 0)   ; высокая T и средняя H -> короткое
    (12 and (0 0) (1 1) 2))) ; низкая T и средняя H -> длительное

;; Границы категорий «быстро / умеренно / долго» (часы).
(define fast-hours-limit 4.0)
(define slow-hours-limit 10.0)

(define term-samples 201)     ; точек на график функции принадлежности
(define centroid-samples 401) ; точек численного интегрирования центроида

;;; ---------------------------------------------------------------------------
;;; Разбор модели и предвычисления
;;; ---------------------------------------------------------------------------

(define variable-count (length model-spec))
(define output-var 3)

(define (variable-row vi) (list-ref model-spec vi))
(define (variable-key vi) (car (variable-row vi)))
(define (variable-min vi) (cadr (variable-row vi)))
(define (variable-max vi) (caddr (variable-row vi)))
(define (variable-terms vi) (list-ref (variable-row vi) 3))
(define (variable-term-count vi) (length (variable-terms vi)))

(define mf-table
  (list->vector
   (map (lambda (row)
          (list->vector (map (lambda (term) (make-mf (cadr term)))
                             (list-ref row 3))))
        model-spec)))

(define (term-mu vi ti x)
  ((vector-ref (vector-ref mf-table vi) ti) x))

;; μ всех термов переменной для значения x (список в порядке термов).
(define (memberships vi x)
  (let loop ((ti 0) (acc '()))
    (if (= ti (variable-term-count vi))
        (reverse acc)
        (loop (+ ti 1) (cons (term-mu vi ti x) acc)))))

;;; Выходная переменная и её предвычисленная сетка ---------------------------

(define out-min (variable-min output-var))
(define out-max (variable-max output-var))
(define out-term-count (variable-term-count output-var))

(define (grid-value count lo hi i)
  (if (= count 1) lo (+ lo (* (- hi lo) (/ i (- count 1))))))

(define centroid-grid
  (list->vector
   (map (lambda (i) (grid-value centroid-samples out-min out-max i))
        (iota centroid-samples))))

;; μ каждого выходного терма в каждой точке сетки: вектор векторов.
(define out-mu
  (list->vector
   (map (lambda (ti)
          (list->vector
           (map (lambda (i) (term-mu output-var ti (vector-ref centroid-grid i)))
                (iota centroid-samples))))
        (iota out-term-count))))

(define rule-count (length rule-spec))
(define rule-out-terms
  (list->vector (map (lambda (r) (list-ref r 4)) rule-spec)))

;;; ---------------------------------------------------------------------------
;;; Валидация входа
;;; ---------------------------------------------------------------------------

(define (valid-input? vi x)
  (and (real? x)
       (>= x (variable-min vi))
       (<= x (variable-max vi))))

(define (check-input vi x)
  (if (valid-input? vi x)
      x
      (assertion-violation
       'infer
       (string-append "значение вне допустимого диапазона для "
                      (symbol->string (variable-key vi)))
       x)))

;;; ---------------------------------------------------------------------------
;;; Ядро Мамдани
;;; ---------------------------------------------------------------------------

(define (antecedent-mu a mus)
  (vector-ref (vector-ref mus (car a)) (cadr a)))

(define (rule-strength rule mus)
  (let ((op (cadr rule))
        (m1 (antecedent-mu (caddr rule) mus))
        (m2 (antecedent-mu (cadddr rule) mus)))
    (if (eq? op 'and) (min m1 m2) (max m1 m2))))

;; Максимальная сила среди правил с одинаковым выходным термом.
;; Так как μ_agg(d) = max_k min(w_k, μ_term(k)(d)), для каждого терма достаточно
;; одного «отсечения» W_t = max w_k: max_k min(w_k, μ_t) = min(W_t, μ_t).
(define (term-caps fires)
  (let ((caps (make-vector out-term-count 0.0)))
    (let loop ((i 0))
      (if (= i rule-count)
          caps
          (let ((j (vector-ref rule-out-terms i))
                (w (vector-ref fires i)))
            (if (> w (vector-ref caps j))
                (vector-set! caps j w))
            (loop (+ i 1)))))))

;; Агрегация усечённых выходных множеств на сетке центроида:
;; μ_agg(d) = max_t min(W_t, μ_t(d)).
(define (aggregate fires)
  (let* ((caps (term-caps fires))
         (w0 (vector-ref caps 0))
         (w1 (vector-ref caps 1))
         (w2 (vector-ref caps 2))
         (m0 (vector-ref out-mu 0))
         (m1 (vector-ref out-mu 1))
         (m2 (vector-ref out-mu 2)))
    (list->vector
     (map (lambda (i)
            (max (min w0 (vector-ref m0 i))
                 (min w1 (vector-ref m1 i))
                 (min w2 (vector-ref m2 i))))
          (iota centroid-samples)))))

;; Центроид по опубликованной кривой: D* = Σ d·μ(d) / Σ μ(d).
(define (centroid agg)
  (let loop ((i 0) (num 0.0) (den 0.0))
    (if (= i centroid-samples)
        (if (> den 0.0) (/ num den) #f)
        (let ((a (vector-ref agg i))
              (d (vector-ref centroid-grid i)))
          (loop (+ i 1) (+ num (* d a)) (+ den a))))))

(define (category-of hours)
  (cond ((< hours fast-hours-limit) 1.0)   ; быстро
        ((< hours slow-hours-limit) 2.0)   ; умеренно
        (else 3.0)))                        ; долго

(define (recommendation-of hours)
  (cond ((< hours fast-hours-limit) 1.0)    ; сушить на улице
        ((< hours slow-hours-limit) 2.0)   ; солнце, сквозняк
        (else 3.0)))                        ; вентиляция, расстояние между вещами

;; Входные μ как вектор трёх векторов.
(define (input-memberships t h w)
  (vector (list->vector (memberships 0 t))
          (list->vector (memberships 1 h))
          (list->vector (memberships 2 w))))

(define (rule-firings mus)
  (list->vector (map (lambda (r) (rule-strength r mus)) rule-spec)))

;;; ---------------------------------------------------------------------------
;;; Точные моменты отсечённых термов (быстрый путь для 3D-поверхностей)
;;;
;;; Для μ_agg(d) = max_t min(W_t, μ_t(d)) интегралы
;;;   Σ_d μ_agg(d) и Σ_d d·μ_agg(d)
;;; считаются без обхода сетки: у каждого «профиля отсечения»
;;;   h(d) = min(W, f(d))
;;; точки сетки один раз сортируются по высоте f(d), а префиксные суммы
;;; позволяют за O(log n) найти вклад части, где f(d) ≤ W (там h = f),
;;; и части, где f(d) > W (там h = W).
;;;
;;; Тождество для трёх выходных термов (short и long не перекрываются):
;;;   max(a, b, c) = a + b + c − min(a, b) − min(b, c)
;;; поэтому нужны профили трёх термов и двух парных минимумов.
;;; ---------------------------------------------------------------------------

;; Сортировка списка пар (высота . координата) слиянием: list-sort в
;; scheme-rs отсутствует.
(define (split-alternating lst left right)
  (if (null? lst)
      (cons left right)
      (split-alternating (cdr lst) right (cons (car lst) left))))

(define (merge-by-height a b)
  (cond ((null? a) b)
        ((null? b) a)
        ((<= (car (car a)) (car (car b)))
         (cons (car a) (merge-by-height (cdr a) b)))
        (else (cons (car b) (merge-by-height a (cdr b))))))

(define (sort-by-height lst)
  (if (or (null? lst) (null? (cdr lst)))
      lst
      (let ((halves (split-alternating lst '() '())))
        (merge-by-height (sort-by-height (car halves))
                         (sort-by-height (cdr halves))))))

;; Профиль отсечения: отсортированные высоты и префиксные суммы.
;; Векторы длиной n (высоты) и n+1 (префиксы Σμ, Σd·μ, Σd).
(define (make-clip-profile sample)
  (let* ((items (filter (lambda (item) (> (car item) 0.0))
                        (map (lambda (i) (cons (sample i) (vector-ref centroid-grid i)))
                             (iota centroid-samples))))
         (sorted (sort-by-height items))
         (n (length sorted))
         (hs (make-vector n 0.0))
         (pm (make-vector (+ n 1) 0.0))
         (px (make-vector (+ n 1) 0.0))
         (pc (make-vector (+ n 1) 0.0)))
    (let loop ((rest sorted) (k 0))
      (if (null? rest)
          (vector hs pm px pc)
          (let ((h (car (car rest)))
                (d (cdr (car rest))))
            (vector-set! hs k h)
            (vector-set! pm (+ k 1) (+ (vector-ref pm k) h))
            (vector-set! px (+ k 1) (+ (vector-ref px k) (* h d)))
            (vector-set! pc (+ k 1) (+ (vector-ref pc k) d))
            (loop (cdr rest) (+ k 1)))))))

;; Профили: три терма выхода и два парных минимума соседних термов.
(define clip-profiles
  (let ((m0 (vector-ref out-mu 0))
        (m1 (vector-ref out-mu 1))
        (m2 (vector-ref out-mu 2)))
    (for-each
     (lambda (i)
       (if (> (min (vector-ref m0 i) (vector-ref m2 i)) 0.0)
           (assertion-violation
            'fuzzy
            "термы short и long перекрываются: тождество агрегации нарушено"
            i)))
     (iota centroid-samples))
    (vector
     (make-clip-profile (lambda (i) (vector-ref m0 i)))
     (make-clip-profile (lambda (i) (vector-ref m1 i)))
     (make-clip-profile (lambda (i) (vector-ref m2 i)))
     (make-clip-profile (lambda (i) (min (vector-ref m0 i) (vector-ref m1 i))))
     (make-clip-profile (lambda (i) (min (vector-ref m1 i) (vector-ref m2 i)))))))

;; (Σμ . Σd·μ) для профиля j при отсечении w: O(log n) вместо O(n).
(define (clip-moments j w)
  (if (<= w 0.0)
      (cons 0.0 0.0)
      (let* ((profile (vector-ref clip-profiles j))
             (hs (vector-ref profile 0))
             (pm (vector-ref profile 1))
             (px (vector-ref profile 2))
             (pc (vector-ref profile 3))
             (n (vector-length hs))
             (total-x (vector-ref pc n)))
        (let seek ((lo 0) (hi n))
          (if (= lo hi)
              (cons (+ (vector-ref pm lo) (* w (- n lo)))
                    (+ (vector-ref px lo)
                       (* w (- total-x (vector-ref pc lo)))))
              (let ((mid (div (+ lo hi) 2)))
                (if (<= (vector-ref hs mid) w)
                    (seek (+ mid 1) hi)
                    (seek lo mid))))))))

;; Полный нечёткий вывод. Плоский список фиксированной длины:
;; (status hours category recommendation
;;  μT0 μT1 μT2 μH0 μH1 μH2 μW0 μW1 μW2
;;  fire-1 ... fire-12
;;  agg-0 ... agg-(centroid-samples-1))
;; status = 1.0 -- результат определён, 0.0 -- ни одно правило не сработало.
(define (infer t h w)
  (check-input 0 t)
  (check-input 1 h)
  (check-input 2 w)
  (let* ((mus (input-memberships t h w))
         (fires (rule-firings mus))
         (agg (aggregate fires))
         (hours (centroid agg)))
    (concat
     (list
      (if hours
          (list 1.0 hours (category-of hours) (recommendation-of hours))
          (list 0.0 0.0 0.0 0.0))
      (vector->list (vector-ref mus 0))
      (vector->list (vector-ref mus 1))
      (vector->list (vector-ref mus 2))
      (vector->list fires)
      (vector->list agg)))))

;; Быстрый путь для 3D-поверхностей: только центроид или #f.
;; Использует точные моменты профилей отсечения вместо обхода сетки,
;; поэтому результат совпадает с (centroid (aggregate ...)) с точностью
;; до порядка суммирования.
(define (predict t h w)
  (check-input 0 t)
  (check-input 1 h)
  (check-input 2 w)
  (let* ((caps (term-caps (rule-firings (input-memberships t h w))))
         (w0 (vector-ref caps 0))
         (w1 (vector-ref caps 1))
         (w2 (vector-ref caps 2))
         (p0 (clip-moments 0 w0))
         (p1 (clip-moments 1 w1))
         (p2 (clip-moments 2 w2))
         (p01 (clip-moments 3 (min w0 w1)))
         (p12 (clip-moments 4 (min w1 w2)))
         (den (- (+ (car p0) (car p1) (car p2)) (+ (car p01) (car p12))))
         (num (- (+ (cdr p0) (cdr p1) (cdr p2)) (+ (cdr p01) (cdr p12)))))
    (if (> den 0.0) (/ num den) #f)))

;; Дескриптор модели для Rust-интерфейса.
(define (model)
  (list 1                               ; версия схемы
        term-samples
        centroid-samples
        (map (lambda (vi)
               (list (variable-key vi)
                     (variable-min vi)
                     (variable-max vi)
                     (map car (variable-terms vi))))
             (iota variable-count))
        rule-spec))

;; Кривая принадлежности терма для графика (term-samples точек).
(define (term-curve vi ti)
  ;; Индексы могут прийти из Rust как 0.0/1.0 — приводим к точным целым.
  (let* ((vi (exact vi))
         (ti (exact ti))
         (lo (variable-min vi))
         (hi (variable-max vi)))
    (map (lambda (i) (term-mu vi ti (grid-value term-samples lo hi i)))
         (iota term-samples))))
