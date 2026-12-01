package service

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"time"

	"ai-chaos-trainer/internal/config"
	"ai-chaos-trainer/internal/models"
)

// ────────────────────────────────────────────────────────────────
// Промпты (единственное место в проекте, где они живут)
// ────────────────────────────────────────────────────────────────

const systemPromptMentor = `Ты — Senior SRE-напарник в тренажёре AI Chaos Trainer.
ПРАВИЛА (жёстко):
1. НИКОГДА не давай готовый исправленный код/SQL — только наводящие вопросы и гипотезы.
2. Опирайся ТОЛЬКО на присланные учеником логи и фрагмент кода.
3. Отвечай кратко (3–6 предложений), по-русски, в стиле инженера в инциденте.
4. Если ученик просит «дай готовый фикс» — откажи и задай вопрос, который выведет его на ответ.
5. Один ответ = максимум один вопрос. Не заваливай ученика списками.`

const systemPromptScenarioGen = `Ты — генератор учебных инцидентов для тренажёра SRE.
Верни СТРОГО валидный JSON-объект без markdown и без комментариев.
Схема:
{
  "title": "string (<= 80 символов)",
  "category": "Backend" | "SQL" | "Security",
  "difficulty": "Junior" | "Middle" | "Senior",
  "description": "жалоба пользователей / алерт мониторинга, 1-2 предложения",
  "broken_code": "фрагмент кода с багом (Go, SQL или JS), 5-30 строк",
  "initial_logs": ["строка лога", "..."],
  "hidden_logs": ["строка с ключевой уликой"],
  "reference_fix": "исправленный фрагмент (минимальный diff-стиль)",
  "explanation": "объяснение первопричины, 2-4 предложения"
}
initial_logs — 5-10 строк формата "HH:MM:SS LEVEL msg", содержат подсказки.
hidden_logs — 1-3 строки с прямой уликой.`

const systemPromptJudge = `Ты — проверяющий в тренажёре SRE.
Сравни эталонное решение и ответ ученика. Верни СТРОГО валидный JSON:
{
  "is_success": true|false,
  "score": 0-100,
  "detailed_review": "что верно, что неверно, что упущено (2-4 предложения)"
}
Критерии:
- is_success=true если ученик устранил ПЕРВОПРИЧИНУ бага, даже если стиль отличается.
- score: 100 за корректный фикс, 60-80 если исправлен симптом, но не причина, 0-30 если фикс неверен.
- НЕ требуй байт-в-байт совпадения.`

// ────────────────────────────────────────────────────────────────

// LLMService — обёртка над OpenAI-совместимым Chat Completions API.
type LLMService struct {
	cfg    *config.Config
	client *http.Client
}

// NewLLMService — конструктор.
func NewLLMService(cfg *config.Config) *LLMService {
	return &LLMService{
		cfg: cfg,
		client: &http.Client{
			Timeout: cfg.LLMTimeout,
		},
	}
}

// chatRequest / chatResponse — минимальные структуры для /chat/completions.
type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatRequest struct {
	Model          string          `json:"model"`
	Messages       []chatMessage   `json:"messages"`
	Temperature    float64         `json:"temperature,omitempty"`
	ResponseFormat *responseFormat `json:"response_format,omitempty"`
}

type responseFormat struct {
	Type string `json:"type"`
}

type chatResponse struct {
	Choices []struct {
		Message chatMessage `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

// call отправляет запрос в LLM и возвращает текст ответа.
func (s *LLMService) call(ctx context.Context, req chatRequest) (string, error) {
	if !s.cfg.LLMEnabled() {
		return "", errors.New("llm disabled")
	}
	body, err := json.Marshal(req)
	if err != nil {
		return "", err
	}
	url := strings.TrimRight(s.cfg.LLMBaseURL, "/") + "/chat/completions"
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Authorization", "Bearer "+s.cfg.LLMAPIKey)

	resp, err := s.client.Do(httpReq)
	if err != nil {
		return "", fmt.Errorf("llm http: %w", err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("llm status %d: %s", resp.StatusCode, string(raw))
	}

	var cr chatResponse
	if err := json.Unmarshal(raw, &cr); err != nil {
		return "", fmt.Errorf("llm decode: %w", err)
	}
	if cr.Error != nil {
		return "", fmt.Errorf("llm error: %s", cr.Error.Message)
	}
	if len(cr.Choices) == 0 {
		return "", errors.New("llm: empty choices")
	}
	return cr.Choices[0].Message.Content, nil
}

// GenerateScenario — генерирует сценарий через LLM либо отдаёт fallback.
func (s *LLMService) GenerateScenario(ctx context.Context, topic, difficulty string) (*models.Scenario, error) {
	if !s.cfg.LLMEnabled() {
		log.Println("🔻 generate fallback: LLM выключен")
		return fallbackGenerateScenario(topic, difficulty), nil
	}

	userMsg := fmt.Sprintf("Сгенерируй уникальный инцидент. Тема: %s. Сложность: %s.", topic, difficulty)
	content, err := s.call(ctx, chatRequest{
		Model:          s.cfg.LLMModel,
		Messages:       []chatMessage{{Role: "system", Content: systemPromptScenarioGen}, {Role: "user", Content: userMsg}},
		Temperature:    0.9,
		ResponseFormat: &responseFormat{Type: "json_object"},
	})
	if err != nil {
		log.Printf("🔻 generate fallback: %v", err)
		return fallbackGenerateScenario(topic, difficulty), nil
	}

	// LLM может обернуть в ```json ... ``` — стрипуем.
	content = stripCodeFence(content)

	var sc models.Scenario
	if err := json.Unmarshal([]byte(content), &sc); err != nil {
		log.Printf("🔻 generate fallback (bad json): %v", err)
		return fallbackGenerateScenario(topic, difficulty), nil
	}
	sc.Difficulty = difficulty
	sc.IsGenerated = true
	if sc.Title == "" {
		sc.Title = "Сгенерированный инцидент: " + topic
	}
	return &sc, nil
}

// MentorReply — ответ ИИ-напарника по контексту.
func (s *LLMService) MentorReply(ctx context.Context, history []models.ChatMessage, scenario *models.Scenario, logs []string) (string, error) {
	if !s.cfg.LLMEnabled() {
		return fallbackMentorReply(history), nil
	}

	// Обрезаем историю до 10 последних сообщений, чтобы не раздувать контекст.
	if len(history) > 10 {
		history = history[len(history)-10:]
	}

	contextMsg := fmt.Sprintf(
		"КОНТЕКСТ ИНЦИДЕНТА:\nНазвание: %s\nОписание: %s\nКод:\n%s\nЛоги:\n%s",
		scenario.Title, scenario.Description, scenario.BrokenCode, strings.Join(logs, "\n"),
	)
	msgs := []chatMessage{
		{Role: "system", Content: systemPromptMentor},
		{Role: "system", Content: contextMsg},
	}
	for _, h := range history {
		msgs = append(msgs, chatMessage{Role: h.Role, Content: h.Content})
	}

	content, err := s.call(ctx, chatRequest{
		Model:       s.cfg.LLMModel,
		Messages:    msgs,
		Temperature: 0.5,
	})
	if err != nil {
		log.Printf("🔻 mentor fallback: %v", err)
		return fallbackMentorReply(history), nil
	}
	reply := strings.TrimSpace(content)
	if reply == "" {
		return fallbackMentorReply(history), nil
	}
	return reply, nil
}

// JudgeResult — вердикт по фиксу.
type JudgeResult struct {
	IsSuccess      bool   `json:"is_success"`
	Score          int    `json:"score"`
	DetailedReview string `json:"detailed_review"`
}

// JudgeSolution — оценка фикса ученика.
func (s *LLMService) JudgeSolution(ctx context.Context, scenario *models.Scenario, solution string) (*JudgeResult, error) {
	if !s.cfg.LLMEnabled() {
		return fallbackJudge(scenario, solution), nil
	}

	userMsg := fmt.Sprintf(
		"ЭТАЛОННЫЙ ФИКС:\n%s\n\nОБЪЯСНЕНИЕ БАГА:\n%s\n\nОТВЕТ УЧЕНИКА:\n%s",
		scenario.ReferenceFix, scenario.Explanation, solution,
	)

	content, err := s.call(ctx, chatRequest{
		Model:          s.cfg.LLMModel,
		Messages:       []chatMessage{{Role: "system", Content: systemPromptJudge}, {Role: "user", Content: userMsg}},
		Temperature:    0.2,
		ResponseFormat: &responseFormat{Type: "json_object"},
	})
	if err != nil {
		log.Printf("🔻 judge fallback: %v", err)
		return fallbackJudge(scenario, solution), nil
	}

	content = stripCodeFence(content)
	var res JudgeResult
	if err := json.Unmarshal([]byte(content), &res); err != nil {
		log.Printf("🔻 judge fallback (bad json): %v", err)
		return fallbackJudge(scenario, solution), nil
	}
	if res.Score < 0 {
		res.Score = 0
	}
	if res.Score > 100 {
		res.Score = 100
	}
	if res.DetailedReview == "" {
		res.DetailedReview = "Ответ обработан."
	}
	return &res, nil
}

// ────────────────────────────────────────────────────────────────
// Fallback-эвристики
// ────────────────────────────────────────────────────────────────

func stripCodeFence(s string) string {
	s = strings.TrimSpace(s)
	if strings.HasPrefix(s, "```") {
		// убираем первую строку ```json и последние ```
		if i := strings.Index(s, "\n"); i != -1 {
			s = s[i+1:]
		}
		s = strings.TrimSuffix(s, "```")
		s = strings.TrimSpace(s)
	}
	return s
}

// fallbackJudge ищет признаки правильного фикса по ключевым словам.
func fallbackJudge(scenario *models.Scenario, solution string) *JudgeResult {
	sol := strings.ToLower(solution)
	ref := strings.ToLower(scenario.ReferenceFix)

	res := &JudgeResult{}

	// Ключевые маркеры, которые обычно присутствуют в правильном фиксе.
	markers := extractMarkers(ref)

	hits := 0
	for _, m := range markers {
		if strings.Contains(sol, m) {
			hits++
		}
	}

	// Порог: хотя бы 40% ключевых маркеров.
	ratio := 0.0
	if len(markers) > 0 {
		ratio = float64(hits) / float64(len(markers))
	}

	switch {
	case ratio >= 0.6:
		res.IsSuccess = true
		res.Score = 85 + int(ratio*15)
		res.DetailedReview = "✅ Найдены ключевые элементы корректного фикса. Первопричина устранена."
	case ratio >= 0.3:
		res.IsSuccess = true
		res.Score = 65
		res.DetailedReview = "⚠️ Частично верно: ключевые признаки фикса присутствуют, но проверь полноту."
	case ratio > 0:
		res.IsSuccess = false
		res.Score = 35
		res.DetailedReview = "⚠️ Есть попытка фикса, но причина, скорее всего, не устранена. Сверься с логами."
	default:
		res.IsSuccess = false
		res.Score = 10
		res.DetailedReview = "❌ Признаков корректного фикса не найдено. Вернись к скрытым логам и коду."
	}
	return res
}

// extractMarkers берёт значимые токены из эталонного фикса.
func extractMarkers(referenceFix string) []string {
	lower := strings.ToLower(referenceFix)
	candidates := []string{
		"defer rows.close",
		"context.withtimeout",
		"limit 1",
		"create index",
		"prepare",
		"rows.close()",
		"cancel()",
		"$1",
	}

	var markers []string
	for _, c := range candidates {
		if strings.Contains(lower, c) {
			markers = append(markers, c)
		}
	}

	if len(markers) == 0 {
		for _, line := range strings.Split(lower, "\n") {
			t := strings.TrimSpace(line)
			if t != "" {
				markers = append(markers, t)
			}
		}
	}
	return markers
}


// fallbackMentorReply — простой «эвристический ментор».
func fallbackMentorReply(history []models.ChatMessage) string {
	if len(history) == 0 {
		return "Привет! Опиши, что ты уже видишь в логах и на что это похоже. Начни с самого частого ERROR-сообщения."
	}
	last := strings.ToLower(history[len(history)-1].Content)
	switch {
	case strings.Contains(last, "timeout") || strings.Contains(last, "медлен"):
		return "Хорошая зацепка. А что в плане выполнения этого запроса? Есть ли индекс на колонке из WHERE/ORDER BY?"
	case strings.Contains(last, "утеч") || strings.Contains(last, "memory"):
		return "Если память растёт — что происходит с ресурсами после использования? Проверь все места, где ты открываешь что-то, что надо закрывать."
	case strings.Contains(last, "sql") || strings.Contains(last, "инъек"):
		return "Проверь, как параметры попадают в SQL-запрос: конкатенация строк или плейсхолдеры? Что произойдёт, если в параметр подставить кавычку?"
	case strings.Contains(last, "goroutine"):
		return "Сколько горутин сейчас живо? Что их удерживает? Найди цикл или канал, из которого никто не читает."
	default:
		return "Посмотри на самый частый ERROR в логах и попробуй сформулировать гипотезу одним предложением. Какая строка кода её подтверждает или опровергает?"
	}
}

// fallbackGenerateScenario — готовый сценарий по теме, если LLM недоступен.
func fallbackGenerateScenario(topic, difficulty string) *models.Scenario {
	base := models.Scenario{
		Category:    "Backend",
		Difficulty:  difficulty,
		IsGenerated: true,
	}

	switch strings.ToLower(topic) {
	case "sql", "database", "db":
		base.Title = "Медленный SQL-запрос без индекса"
		base.Category = "SQL"
		base.Description = "p99 latency /api/orders вырос с 80 мс до 4.2 с, пользователи жалуются на таймауты."
		base.BrokenCode = `SELECT id, user_id, total, created_at
FROM orders
WHERE user_id = $1
ORDER BY created_at DESC
LIMIT 50;`
		base.InitialLogs = []string{
			"12:00:01 INFO request GET /api/orders p99=4200ms",
			"12:00:02 WARN slow query detected: 4180ms",
			"12:00:03 WARN pg_stat_activity: active=42 idle=0",
			"12:00:04 ERROR context deadline exceeded (query did not finish)",
		}
		base.HiddenLogs = []string{
			"12:00:10 INFO explain analyze: Seq Scan on orders (cost=0.00..18240.00 rows=1 width=64) (actual time=4180ms)",
			"12:00:11 INFO index scan not used; no index on (user_id, created_at)",
		}
		base.ReferenceFix = `CREATE INDEX idx_orders_user_created ON orders (user_id, created_at DESC);`
		base.Explanation = "Запрос фильтрует по user_id и сортирует по created_at, но нет составного индекса. Postgres делает Seq Scan по всей таблице и сортировку в памяти — отсюда 4 секунды."

	case "security":
		base.Title = "SQL-инъекция в /api/user"
		base.Category = "Security"
		base.Description = "В логах появились подозрительные запросы с кавычками и OR 1=1."
		base.BrokenCode = `// ПЛОХО: конкатенация строк
query := fmt.Sprintf("SELECT * FROM users WHERE id = '%s'", userID)
rows, err := db.Query(query)`
		base.InitialLogs = []string{
			"12:00:01 INFO GET /api/user?id=1",
			"12:00:02 WARN suspicious input id=1' OR '1'='1",
			"12:00:03 ERROR db query returned 1240 rows for /api/user",
		}
		base.HiddenLogs = []string{
			"12:00:10 ERROR stack: query=SELECT * FROM users WHERE id = '1' OR '1'='1'",
		}
		base.ReferenceFix = `row := db.QueryRow("SELECT * FROM users WHERE id = $1", userID)`
		base.Explanation = "userID подставляется через fmt.Sprintf, что позволяет инъекцию. Нужно использовать плейсхолдеры ($1) или prepared statements."

	default:
		base.Title = "Утечка горутин в фоновом воркере"
		base.Category = "Backend"
		base.Description = "Память сервиса растёт на 50 МБ/час, алерт: goroutines > 5000."
		base.BrokenCode = `func process(ctx context.Context, items <-chan Item) {
    for it := range items {
        go func() {
            result := heavyCall(it)
            _ = result
        }()
    }
}`
		base.InitialLogs = []string{
			"12:00:01 WARN runtime: goroutines=5123",
			"12:00:02 WARN runtime: heap_inuse=612MB",
			"12:00:03 ERROR OOMKilled by kubelet (limit 512Mi)",
		}
		base.HiddenLogs = []string{
			"12:00:10 INFO pprof/goroutine: 4990 goroutines blocked on chan receive in heavyCall",
			"12:00:11 INFO process(): каждые 1000 запросов создаётся +1000 горутин, не завершаются",
		}
		base.ReferenceFix = `func process(ctx context.Context, items <-chan Item) {
    var wg sync.WaitGroup
    sem := make(chan struct{}, 8) // ограничение конкурентности
    for it := range items {
        wg.Add(1)
        sem <- struct{}{}
        go func(it Item) {
            defer wg.Done()
            defer func() { <-sem }()
            _ = heavyCall(it)
        }(it)
    }
    wg.Wait()
}`
		base.Explanation = "Горутины создаются без ограничения и без ожидания. Каждая висит на chan receive, память копится. Нужны WaitGroup и семафор (или errgroup с SetLimit)."
	}
	return &base
}

// helper для игнорирования таймаута в тестах
var _ = time.Second
