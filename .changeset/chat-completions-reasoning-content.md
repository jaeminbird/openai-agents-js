---
'@openai/agents-openai': patch
---

feat(openai): Add an opt-in `replayReasoningContent` option to `OpenAIChatCompletionsModel` that replays `reasoning_content` (DeepSeek, Qwen, Kimi, GLM) only to models configured with the same app-assigned destination label (#2110).
