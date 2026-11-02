import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  Agent,
  handoff,
  Runner,
  setTracingDisabled,
  tool,
} from '@openai/agents-core';
import { z } from 'zod';
import {
  OpenAIChatCompletionsModel,
  type OpenAIChatCompletionsModelOptions,
} from '../src/openaiChatCompletionsModel';

type FakeMessage = {
  role: 'assistant';
  content: string | null;
  reasoning_content?: string;
  tool_calls?: {
    id: string;
    type: 'function';
    function: { name: string; arguments: string };
  }[];
};

// DeepSeek thinking mode returns `reasoning_content` and rejects a follow-up
// request whose assistant tool-call message omits it:
// https://api-docs.deepseek.com/guides/thinking_mode#tool-calls
function makeClient(
  baseURL: string,
  stream: boolean,
  reply: (messages: any[]) => FakeMessage,
) {
  const create = vi.fn().mockImplementation(async (body: any) => {
    const message = reply(body.messages);
    const finish_reason = message.tool_calls ? 'tool_calls' : 'stop';
    if (!stream) {
      return {
        id: 'cmpl',
        choices: [{ index: 0, message, finish_reason }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      };
    }
    const chunk = (delta: any, finish: string | null = null) => ({
      id: 'cmpl',
      created: 0,
      model: 'fake',
      object: 'chat.completion.chunk',
      choices: [{ index: 0, delta, finish_reason: finish }],
    });
    return {
      async *[Symbol.asyncIterator]() {
        yield chunk({ role: 'assistant' });
        if (message.reasoning_content) {
          // Split across two deltas to cover accumulation.
          yield chunk({
            reasoning_content: message.reasoning_content.slice(0, 5),
          });
          yield chunk({
            reasoning_content: message.reasoning_content.slice(5),
          });
        }
        if (message.tool_calls) {
          yield chunk({ tool_calls: [{ index: 0, ...message.tool_calls[0] }] });
        } else {
          yield chunk({ content: message.content });
        }
        yield chunk({}, finish_reason);
      },
    };
  });
  return { create, client: { chat: { completions: { create } }, baseURL } };
}

function toolCall(name: string, args: string): FakeMessage {
  return {
    role: 'assistant',
    content: null,
    reasoning_content: `I should call ${name}.`,
    tool_calls: [
      {
        id: `call_${name}`,
        type: 'function',
        function: { name, arguments: args },
      },
    ],
  };
}

const getWeather = tool({
  name: 'get_weather',
  description: 'Get the weather',
  parameters: z.object({ city: z.string() }),
  execute: async ({ city }) => `sunny in ${city}`,
});

function deepSeekToolLoop(
  stream: boolean,
  options: OpenAIChatCompletionsModelOptions,
) {
  const { create, client } = makeClient(
    'https://api.deepseek.com',
    stream,
    (messages) =>
      messages.some((m) => m.role === 'tool')
        ? {
            role: 'assistant',
            content: 'Sunny in Paris.',
            reasoning_content: 'The tool answered.',
          }
        : toolCall('get_weather', '{"city":"Paris"}'),
  );
  const agent = new Agent({
    name: 'DeepSeek agent',
    model: new OpenAIChatCompletionsModel(
      client as any,
      'deepseek-reasoner',
      options,
    ),
    tools: [getWeather],
  });
  return { create, agent };
}

async function runToCompletion(agent: Agent<any, any>, stream: boolean) {
  const result = await new Runner().run(agent, 'Weather in Paris?', {
    stream: stream as any,
  });
  if (stream) {
    for await (const _event of result as any) {
      // Consume the stream.
    }
    await (result as any).completed;
  }
  return result;
}

function assistantMessages(create: ReturnType<typeof vi.fn>, call: number) {
  return create.mock.calls[call][0].messages.filter(
    (m: any) => m.role === 'assistant',
  );
}

describe('Chat Completions reasoning_content replay', () => {
  beforeEach(() => {
    setTracingDisabled(true);
  });

  for (const stream of [false, true]) {
    it(`replays reasoning_content to the same endpoint when replayReasoningContent is on (stream: ${stream})`, async () => {
      const { create, agent } = deepSeekToolLoop(stream, {
        replayReasoningContent: true,
      });

      const result = await runToCompletion(agent, stream);

      expect(result.finalOutput).toBe('Sunny in Paris.');
      expect(create).toHaveBeenCalledTimes(2);
      const [replayed] = assistantMessages(create, 1);
      expect(replayed).toMatchObject({
        tool_calls: [expect.objectContaining({ id: 'call_get_weather' })],
        reasoning_content: 'I should call get_weather.',
      });
      expect(replayed).not.toHaveProperty('reasoning');
    });

    it(`does not read or replay reasoning_content by default (stream: ${stream})`, async () => {
      const { create, agent } = deepSeekToolLoop(stream, {});

      const result = await runToCompletion(agent, stream);

      expect(result.finalOutput).toBe('Sunny in Paris.');
      const [replayed] = assistantMessages(create, 1);
      expect(replayed).not.toHaveProperty('reasoning_content');
      expect(replayed).not.toHaveProperty('reasoning');
      expect(
        result.newItems.some((item) => item.type === 'reasoning_item'),
      ).toBe(false);
    });

    for (const destination of [
      { name: 'opted in', options: { replayReasoningContent: true } },
      { name: 'default', options: {} },
    ]) {
      it(`sends no reasoning to a different endpoint after a handoff (${destination.name} destination, stream: ${stream})`, async () => {
        const other = makeClient('https://other.example/v1', stream, () => ({
          role: 'assistant',
          content: 'Handled.',
        }));
        const otherAgent = new Agent({
          name: 'Other agent',
          model: new OpenAIChatCompletionsModel(
            other.client as any,
            'other-model',
            destination.options,
          ),
        });
        const transfer = handoff(otherAgent);
        const deepSeek = makeClient('https://api.deepseek.com', stream, () =>
          toolCall(transfer.toolName, '{}'),
        );
        const agent = new Agent({
          name: 'DeepSeek agent',
          model: new OpenAIChatCompletionsModel(
            deepSeek.client as any,
            'deepseek-reasoner',
            { replayReasoningContent: true },
          ),
          handoffs: [transfer],
        });

        const result = await runToCompletion(agent, stream);

        expect(result.finalOutput).toBe('Handled.');
        expect(other.create).toHaveBeenCalledTimes(1);
        const sent = JSON.stringify(other.create.mock.calls[0][0].messages);
        expect(sent).toContain(transfer.toolName);
        expect(sent).not.toContain('I should call');
        expect(sent).not.toContain('"reasoning');
        // The reasoning item stays in the run history for the original endpoint.
        expect(
          result.newItems.some((item) => item.type === 'reasoning_item'),
        ).toBe(true);
      });
    }
  }
});
