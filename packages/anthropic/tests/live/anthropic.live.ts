// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

// Live: Anthropic Messages API via createLlm (env ANTHROPIC_API_KEY).
// Run: `bun run test:live anthropic` from repo root (never run by `bun test`).
// Requests: 11 (listModels; 5 generate calls + 2-job worker on claude-haiku-5-5; unknown model; web search on
// claude-sonnet-5-5; thinking budget on claude-haiku-4-5) + at most 1 in timeout test (1 ms timeout, usually
// aborted before response). No retries (`LIVE_LIMITER`).

import { describe, expect, it } from 'bun:test';
import { assistantMessage, createLlm, type LlmMessage, type LlmOutput, toolMessage } from '@smart-llm/core';
import {
    CLASSIFY_SCHEMA,
    classifyMessages,
    describeOutput,
    expectError,
    expectGenerateWorker,
    expectOk,
    expectTimeoutHalt,
    isLive,
    LIVE_LIMITER,
    REASONING_PROMPT,
    REQUEST_TIMEOUT_MS,
    send,
    TOOLS,
    WEATHER_MESSAGES,
    WEATHER_RESULT,
} from '../../../core/tests/live/shared.js';
import { createAnthropicProvider } from '../../src/index.js';

// -------------------------------------------------------------------
// --- 1. Constants
// -------------------------------------------------------------------

/** Default model: cheapest current Claude. */
const MODEL = 'claude-haiku-5-5';

/** Model for web search and `thinkingOff: 'between_tools'` (one request). */
const SONNET = 'claude-sonnet-5-5';

/** Model for manual thinking budget (only current model accepting `budget_tokens`). */
const HAIKU_45 = 'claude-haiku-4-5';

/** Suite runs when selected and env `ANTHROPIC_API_KEY` is set. */
const LIVE = isLive('anthropic', ['ANTHROPIC_API_KEY']);

/** Lazily created test LLM. */
let cached: ReturnType<typeof createTestLlm> | undefined;

// -------------------------------------------------------------------
// --- 2. Private Functions
// -------------------------------------------------------------------

/** Creates test LLM with Haiku 5.5, Sonnet 5.5 (web search), Haiku 4.5 (thinking budget), and unknown model. */
function createTestLlm(timeoutMs: number) {
    return createLlm({
        limiterOptions: LIVE_LIMITER,
        providers: {
            anthropic: {
                adapter: createAnthropicProvider({ timeoutMs }),
                models: {
                    haiku: {
                        model: MODEL,
                        capabilities: {
                            images: true,
                            tools: true,
                            json: true,
                            reasoning: { supported: true, levels: ['none', 'low', 'medium', 'high'] },
                        },
                    },
                    sonnet: {
                        model: SONNET,
                        capabilities: {
                            webSearch: { supported: true },
                            reasoning: { supported: true, levels: ['none', 'low', 'medium', 'high'] },
                        },
                        extra: { thinkingOff: 'between_tools', webSearchTool: { max_uses: 1 } },
                    },
                    haiku45: {
                        model: HAIKU_45,
                        capabilities: { reasoning: { supported: true, levels: ['none', 'low'] } },
                        extra: { thinkingBudgets: { low: 1024 } },
                    },
                    missing: { model: 'claude-nope-0' },
                },
            },
        },
    });
}

/** Returns shared test LLM instance. */
function live(): ReturnType<typeof createTestLlm> {
    cached ??= createTestLlm(REQUEST_TIMEOUT_MS);
    return cached;
}

/** Raw content blocks from first tool call (`extra_content.anthropic.content`). */
function rawBlocks(output: LlmOutput): { type?: unknown }[] {
    const anthropic = output.toolCalls?.[0]?.extra_content?.anthropic as { content?: unknown } | undefined;
    return Array.isArray(anthropic?.content) ? (anthropic.content as { type?: unknown }[]) : [];
}

describe.skipIf(!LIVE)('Anthropic Messages API (live)', () => {
    /** Tool-call turn replayed by the follow-up test. */
    let toolTurn: { messages: LlmMessage[]; output: LlmOutput } | undefined;

    it('listModels: models listed with token limits', async () => {
        const listed = expectOk(
            'listModels',
            await send(
                'listModels',
                () => live().listModels('anthropic'),
                (data) => data.map((model) => model.id).join(' '),
            ),
        );
        expect(listed.map((model) => model.id)).toEqual(expect.arrayContaining([MODEL, SONNET]));
        const haiku = listed.find((model) => model.id === MODEL);
        expect(haiku?.inputTokenLimit ?? 0).toBeGreaterThan(0);
        expect(haiku?.outputTokenLimit ?? 0).toBeGreaterThan(0);
    });

    it('system and developer messages, image, JSON schema (native), usage, thinking off, extra.params', async () => {
        const messages = await classifyMessages();
        const data = expectOk(
            'json',
            await send(
                'json',
                () =>
                    live().haiku(messages, {
                        response_format: {
                            type: 'json_schema',
                            json_schema: { name: 'answer', schema: CLASSIFY_SCHEMA },
                        },
                        max_tokens: 300,
                        reasoning_effort: 'none',
                        extra: { params: { metadata: { user_id: 'live-test' } } },
                    }),
                describeOutput,
            ),
        );
        const json = data.json as { kind?: unknown; word?: unknown };
        expect(json.kind).toBe('noun');
        expect(String(json.word).toUpperCase()).toBe('PELICAN');
        expect(data.finishReason).toBe('end_turn');
        expect(data.usage.inputTokens ?? 0).toBeGreaterThan(0);
        expect(data.usage.outputTokens ?? 0).toBeGreaterThan(0);
        expect([null, 0]).toContain(data.usage.reasoningTokens);
        expect(data.reasoning).toBeUndefined();
        expect(data.settings).toMatchObject({
            name: 'haiku',
            model: MODEL,
            jsonMode: 'native',
            reasoning_effort: 'none',
        });
        expect(data.attempts).toBe(1);
        expect(data.model.startsWith(MODEL)).toBe(true);
    });

    it('json_object with adaptive thinking: reasoning text and tokens', async () => {
        const data = expectOk(
            'reasoning',
            await send(
                'reasoning',
                () =>
                    live().haiku(REASONING_PROMPT, {
                        response_format: { type: 'json_object' },
                        max_tokens: 3000,
                        reasoning_effort: 'medium',
                    }),
                describeOutput,
            ),
        );
        const json = data.json as { a?: unknown; b?: unknown };
        expect(Number(json.a)).toBe(31);
        expect(Number(json.b)).toBe(19);
        expect(data.reasoning ?? '').not.toBe('');
        expect(data.usage.reasoningTokens ?? 0).toBeGreaterThan(0);
        expect(data.settings.reasoning_effort).toBe('medium');
    });

    it('tool call with thinking: raw content blocks', async () => {
        const messages = [...WEATHER_MESSAGES];
        const data = expectOk(
            'tool call',
            await send(
                'tool call',
                () =>
                    live().haiku(messages, {
                        tools: TOOLS,
                        tool_choice: 'auto',
                        max_tokens: 2000,
                        reasoning_effort: 'medium',
                    }),
                describeOutput,
            ),
        );
        const [call] = data.toolCalls ?? [];
        expect(call?.function.name).toBe('get_weather');
        expect(String((JSON.parse(call?.function.arguments ?? '{}') as { city?: unknown }).city)).toContain('Rome');
        expect(data.finishReason).toBe('tool_use');
        const blocks = rawBlocks(data);
        expect(blocks.some((block) => block.type === 'tool_use')).toBe(true);
        expect(blocks.some((block) => block.type === 'thinking')).toBe(true);
        expect(data.settings.tools).toEqual(['get_weather', 'get_time']);
        toolTurn = { messages, output: data };
    });

    it('answer from tool result: verbatim replay, tool_choice none', async () => {
        if (toolTurn === undefined) {
            throw new Error('needs the answer of the tool call test, which failed or did not run');
        }
        const { messages, output } = toolTurn;
        const results = (output.toolCalls ?? []).map((call) => toolMessage(call, WEATHER_RESULT));
        const history = [...messages, assistantMessage(output), ...results];
        const data = expectOk(
            'tool answer',
            await send(
                'tool answer',
                () =>
                    live().haiku(history, {
                        tools: TOOLS,
                        tool_choice: 'none',
                        max_tokens: 500,
                        reasoning_effort: 'medium',
                    }),
                describeOutput,
            ),
        );
        expect(data.text).toContain('17');
        expect(data.toolCalls).toBeUndefined();
    });

    it('forced tool choice: required', async () => {
        const data = expectOk(
            'tool_choice required',
            await send(
                'tool_choice required',
                () =>
                    live().haiku('Hello!', {
                        tools: TOOLS,
                        tool_choice: 'required',
                        max_tokens: 200,
                        reasoning_effort: 'none',
                    }),
                describeOutput,
            ),
        );
        expect(data.toolCalls?.length ?? 0).toBeGreaterThan(0);
        expect(data.settings.tool_choice).toBe('required');
    });

    it('generate worker: drain of a stop sequence job (done) and a truncated job (failed)', async () => {
        await expectGenerateWorker(
            live(),
            'haiku',
            { stop: 'stop_sequence', truncated: 'max_tokens' },
            { reasoning_effort: 'none' },
        );
    });

    it('unknown model: HTTP 404, not retryable', async () => {
        const result = await send('unknown model', () => live().missing('x', { max_tokens: 5 }), describeOutput);
        const error = expectError('unknown model', result, 'http', 404);
        expect(error.retryable).toBe(false);
        expect(error.message.startsWith('HTTP 404')).toBe(true);
    });

    it('web search with sources and thinking between tools (Sonnet)', async () => {
        const data = expectOk(
            'web search',
            await send(
                'web search',
                () =>
                    live().sonnet('Search the web: which organisation develops Zotero? One sentence.', {
                        web_search: true,
                        reasoning_effort: 'none',
                        max_tokens: 600,
                    }),
                describeOutput,
            ),
        );
        expect(data.text.length).toBeGreaterThan(0);
        expect(data.sources?.[0]?.url.startsWith('http')).toBe(true);
        expect(data.settings.web_search).toBe(true);
    });

    it('manual thinking budget (Haiku 4.5)', async () => {
        const data = expectOk(
            'thinking budget',
            await send(
                'thinking budget',
                () =>
                    live().haiku45('What is 17 * 23? Answer with the number only.', {
                        reasoning_effort: 'low',
                        max_tokens: 1500,
                    }),
                describeOutput,
            ),
        );
        expect(data.text).toContain('391');
        expect(data.usage.reasoningTokens ?? 0).toBeGreaterThan(0);
        expect(data.settings).toMatchObject({ reasoning_effort: 'low', extra: { thinkingBudgets: { low: 1024 } } });
    });

    it('1 ms attempt timeout halts with one limiter error', async () => {
        await expectTimeoutHalt('timeout', () => createTestLlm(1).haiku('Say hi.', { max_tokens: 5 }));
    });
});
