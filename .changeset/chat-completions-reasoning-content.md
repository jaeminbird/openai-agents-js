---
'@openai/agents-openai': patch
---

feat(openai): Add an opt-in `replayReasoningContent` option to `OpenAIChatCompletionsModel` that replays `reasoning_content` (DeepSeek, Qwen, Kimi, GLM) only to the endpoint that produced it (#2110).
