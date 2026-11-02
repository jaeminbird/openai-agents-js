import type { protocol } from '@openai/agents-core';

/**
 * Records which endpoint produced reasoning read from `reasoning_content`
 * (DeepSeek, Qwen, Kimi and GLM thinking modes). Stored on the reasoning text
 * rather than the item, because item-level provider data is forwarded to the
 * Responses API.
 */
const REASONING_CONTENT_BASE_URL_KEY = 'reasoningContentBaseURL';

/**
 * Returns the non-empty `reasoning_content` string on a Chat Completions
 * message or stream delta, if any.
 */
export function getReasoningContent(source: object): string | undefined {
  const value = (source as { reasoning_content?: unknown }).reasoning_content;
  return typeof value === 'string' && value !== '' ? value : undefined;
}

export function createReasoningContentText(
  text: string,
  baseURL: string,
): protocol.ReasoningText {
  return {
    type: 'reasoning_text',
    text,
    providerData: { [REASONING_CONTENT_BASE_URL_KEY]: baseURL },
  };
}

/**
 * Returns the endpoint that produced a `reasoning_content` reasoning item, or
 * undefined for reasoning from any other source.
 */
export function getReasoningContentBaseURL(
  item: protocol.ReasoningItem,
): string | undefined {
  const baseURL =
    item.rawContent?.[0]?.providerData?.[REASONING_CONTENT_BASE_URL_KEY];
  return typeof baseURL === 'string' ? baseURL : undefined;
}
