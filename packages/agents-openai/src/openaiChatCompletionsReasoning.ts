import type { protocol } from '@openai/agents-core';

/**
 * Records which app-assigned destination produced reasoning read from
 * `reasoning_content` (DeepSeek, Qwen, Kimi and GLM thinking modes). Only the
 * label the app chose is stored, never connection details such as the base URL
 * or API key. Stored on the reasoning text rather than the item, because
 * item-level provider data is forwarded to the Responses API.
 */
const REASONING_CONTENT_DESTINATION_KEY = 'reasoningContentDestination';

/**
 * Returns the non-empty `reasoning_content` string on a Chat Completions
 * message or stream delta, if any.
 */
export function getReasoningContent(source: object): string | undefined {
  const value = (source as { reasoning_content?: unknown }).reasoning_content;
  return typeof value === 'string' && value !== '' ? value : undefined;
}

export function omitReasoningContent<T extends object>(message: T): T {
  const { reasoning_content: _omitted, ...rest } = message as T & {
    reasoning_content?: unknown;
  };
  return rest as T;
}

export function createReasoningContentText(
  text: string,
  destination: string,
): protocol.ReasoningText {
  return {
    type: 'reasoning_text',
    text,
    providerData: { [REASONING_CONTENT_DESTINATION_KEY]: destination },
  };
}

/**
 * Returns the destination label recorded on a `reasoning_content` reasoning
 * item, or undefined for reasoning from any other source.
 */
export function getReasoningContentDestination(
  item: protocol.ReasoningItem,
): string | undefined {
  const destination =
    item.rawContent?.[0]?.providerData?.[REASONING_CONTENT_DESTINATION_KEY];
  return typeof destination === 'string' ? destination : undefined;
}
