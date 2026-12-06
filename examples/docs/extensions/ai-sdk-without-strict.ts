import { anthropic } from '@ai-sdk/anthropic';
import { Agent } from '@openai/agents';
import { aisdk } from '@openai/agents-extensions/ai-sdk';
import { wrapLanguageModel, type LanguageModelMiddleware } from 'ai';

// Function tools that keep provider-side strict decoding on this model.
const keepStrict = new Set(['issue_refund']);

const removeStrict: LanguageModelMiddleware = {
  async transformParams({ params }) {
    return {
      ...params,
      tools: params.tools?.map((tool) => {
        if (tool.type !== 'function' || keepStrict.has(tool.name)) {
          return tool;
        }
        const { strict: _strict, ...rest } = tool;
        return rest;
      }),
    };
  },
};

// Only this model loses `strict`. Other agents keep their models unchanged.
const model = aisdk(
  wrapLanguageModel({
    model: anthropic('claude-sonnet-4-5'),
    middleware: removeStrict,
  }),
);

const agent = new Agent({
  name: 'Support agent',
  instructions: 'You help customers with their orders.',
  model,
});
