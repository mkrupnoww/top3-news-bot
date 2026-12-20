# Восстановление ранжирования после обрыва связи

До вызова модели в ranking_runs.parameters сохраняется background_snapshot:
полный состав кандидатов, даты/веса/метрики и точный EventRankingModelRequest.
После interrupted GET или остановки процесса daily workflow может вернуть
незавершённый background ranking в running и продолжить тот же ranking ID/key.
Кандидаты заново не выбираются. Первый POST при recovery запрещён: обязателен
checkpoint с response ID. Неизвестный исход POST остаётся blocked, новый запрос
не создаётся. История ошибок сохраняется в background_recoveries.
Последующие ещё не начатые проверки/исправления результата следуют обычному
evaluator; completed ответы читаются из cache. Завершённый daily workflow
возвращается до создания SDK runtimes и Telegram Bot.

Scheduled runner использует saved as_of при повторном входе в тот же день.
Расписание описано в [правилах восстановления](DAILY_RECOVERY_TIMER.md).
Условия перехода на потоковый запрос приведены в [README](../README.md#автоматическое-восстановление-ранжирования).
