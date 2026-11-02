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

const TRUSTED = { replayReasoningContent: { destination: 'ds-prod' } };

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

  it('rejects an empty destination', () => {
    expect(
      () =>
        new OpenAIChatCompletionsModel({} as any, 'deepseek-reasoner', {
          replayReasoningContent: { destination: '' },
        }),
    ).toThrow('replayReasoningContent.destination must be a non-empty string.');
  });

  for (const stream of [false, true]) {
    it(`replays reasoning_content to a model with the same destination (stream: ${stream})`, async () => {
      const { create, agent } = deepSeekToolLoop(stream, TRUSTED);

      const result = await runToCompletion(agent, stream);

      expect(result.finalOutput).toBe('Sunny in Paris.');
      expect(create).toHaveBeenCalledTimes(2);
      const [replayed] = assistantMessages(create, 1);
      expect(replayed).toMatchObject({
        tool_calls: [expect.objectContaining({ id: 'call_get_weather' })],
        reasoning_content: 'I should call get_weather.',
      });
      expect(replayed).not.toHaveProperty('reasoning');
      // Saved run state carries the app's label, not connection details.
      const saved = result.state.toString();
      expect(saved).toContain('"reasoningContentDestination":"ds-prod"');
      expect(saved).not.toContain('api.deepseek.com');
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
      {
        name: 'other endpoint, other destination',
        baseURL: 'https://other.example/v1',
        options: { replayReasoningContent: { destination: 'other' } },
      },
      {
        name: 'other endpoint, not opted in',
        baseURL: 'https://other.example/v1',
        options: {},
      },
      {
        name: 'same endpoint, another account',
        baseURL: 'https://api.deepseek.com',
        options: { replayReasoningContent: { destination: 'ds-staging' } },
      },
    ]) {
      it(`sends no reasoning after a handoff (${destination.name}, stream: ${stream})`, async () => {
        const { other, deepSeek, agent } = handoffPair(
          stream,
          destination.baseURL,
          destination.options,
        );

        const result = await runToCompletion(agent, stream);

        expect(result.finalOutput).toBe('Handled.');
        expect(other.create).toHaveBeenCalledTimes(1);
        const sent = JSON.stringify(other.create.mock.calls[0][0].messages);
        expect(sent).toContain(deepSeek.transferName);
        expect(sent).not.toContain('I should call');
        expect(sent).not.toContain('"reasoning');
        // The reasoning item stays in the run history for its destination.
        expect(
          result.newItems.some((item) => item.type === 'reasoning_item'),
        ).toBe(true);
      });
    }

    it(`keeps reasoning_content off the answer message for other models (stream: ${stream})`, async () => {
      const { agent } = deepSeekToolLoop(stream, TRUSTED);
      const result = await runToCompletion(agent, stream);
      const other = makeClient('https://other.example/v1', false, () => ({
        role: 'assistant',
        content: 'Handled.',
      }));
      const otherAgent = new Agent({
        name: 'Other agent',
        model: new OpenAIChatCompletionsModel(
          other.client as any,
          'other-model',
        ),
      });

      await new Runner().run(otherAgent, [
        ...result.history,
        { role: 'user', content: 'Thanks.' },
      ]);

      const sent = JSON.stringify(other.create.mock.calls[0][0].messages);
      expect(sent).toContain('Sunny in Paris.');
      expect(sent).not.toContain('The tool answered.');
      expect(sent).not.toContain('I should call');
    });

    it(`replays after a handoff to another model with the same destination (stream: ${stream})`, async () => {
      const { other, deepSeek, agent } = handoffPair(
        stream,
        'https://api.deepseek.com',
        TRUSTED,
      );

      const result = await runToCompletion(agent, stream);

      expect(result.finalOutput).toBe('Handled.');
      const [replayed] = other.create.mock.calls[0][0].messages.filter(
        (m: any) => m.role === 'assistant',
      );
      expect(replayed).toMatchObject({
        tool_calls: [
          expect.objectContaining({
            function: expect.objectContaining({ name: deepSeek.transferName }),
          }),
        ],
        reasoning_content: `I should call ${deepSeek.transferName}.`,
      });
    });
  }
});

function handoffPair(
  stream: boolean,
  otherBaseURL: string,
  otherOptions: OpenAIChatCompletionsModelOptions,
) {
  const other = makeClient(otherBaseURL, stream, () => ({
    role: 'assistant',
    content: 'Handled.',
  }));
  const otherAgent = new Agent({
    name: 'Other agent',
    model: new OpenAIChatCompletionsModel(
      other.client as any,
      'other-model',
      otherOptions,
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
      TRUSTED,
    ),
    handoffs: [transfer],
  });
  return {
    other,
    deepSeek: { ...deepSeek, transferName: transfer.toolName },
    agent,
  };
}
