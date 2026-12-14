// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

// Live: DeepSeek chat completions via createLlm (env DEEPSEEK_API_KEY).
// Run: `bun run test:live deepseek` from repo root (never run by `bun test`).
// Requests: 8 (listModels, 4 generate calls on deepseek-flash, 2-job generate worker, unknown model) + at most 1
// in timeout test (1 ms attempt timeout, usually aborted before response). No retries (`LIVE_LIMITER`).

import { describe, expect, it } from 'bun:test';
import { assistantMessage, createLlm, type LlmOutput, toolMessage } from '@smart-llm/core';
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
    log,
    REASONING_PROMPT,
    REQUEST_TIMEOUT_MS,
    send,
    TOOLS,
    WEATHER_MESSAGES,
    WEATHER_RESULT,
} from '../../../core/tests/live/shared.js';
import { createDeepseekProvider } from '../../src/index.js';

// -------------------------------------------------------------------
// --- 1. Constants
// -------------------------------------------------------------------

/** DeepSeek V4.1 Flash. */
const MODEL = 'deepseek-flash';

/** Suite runs when selected and env `DEEPSEEK_API_KEY` is set. */
const LIVE = isLive('deepseek', ['DEEPSEEK_API_KEY']);

/** Lazily created test LLM. */
let cached: ReturnType<typeof createTestLlm> | undefined;

// -------------------------------------------------------------------
// --- 2. Private Functions
// -------------------------------------------------------------------

/** Creates test LLM with `flash` and unknown `missing` models. */
function createTestLlm(timeoutMs: number) {
    return createLlm({
        limiterOptions: LIVE_LIMITER,
        providers: {
            deepseek: {
                adapter: createDeepseekProvider({ timeoutMs }),
                models: {
                    flash: {
                        model: MODEL,
                        capabilities: { images: true, tools: true, json: true, reasoning: { supported: true } },
                    },
                    missing: { model: 'deepseek-nope-0' },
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

describe.skipIf(!LIVE)('DeepSeek (live)', () => {
    /** Tool-call response replayed by the follow-up test. */
    let toolTurn: LlmOutput | undefined;

    it('listModels: model listed', async () => {
        const listed = expectOk(
            'listModels',
            await send(
                'listModels',
                () => live().listModels('deepseek'),
                (data) => data.map((model) => model.id).join(' '),
            ),
        );
        expect(listed.map((model) => model.id)).toContain(MODEL);
    });

    it('system and developer messages, image, JSON schema (prompt mode), usage, thinking off', async () => {
        const messages = await classifyMessages();
        const data = expectOk(
            'json',
            await send(
                'json',
                () =>
                    live().flash(messages, {
                        response_format: {
                            type: 'json_schema',
                            json_schema: { name: 'answer', schema: CLASSIFY_SCHEMA },
                        },
                        max_tokens: 200,
                        reasoning_effort: 'none',
                    }),
                describeOutput,
            ),
        );
        const json = data.json as { kind?: unknown; word?: unknown };
        expect(json.kind).toBe('noun');
        expect(String(json.word).toUpperCase()).toBe('PELICAN');
        expect(data.finishReason).toBe('stop');
        expect(data.usage.inputTokens ?? 0).toBeGreaterThan(0);
        expect(data.usage.outputTokens ?? 0).toBeGreaterThan(0);
        expect(data.usage.reasoningTokens ?? 0).toBe(0);
        expect(data.reasoning).toBeUndefined();
        expect(data.settings).toMatchObject({
            name: 'flash',
            model: MODEL,
            jsonMode: 'prompt',
            reasoning_effort: 'none',
        });
        expect(data.attempts).toBe(1);
    });

    it('json_object with thinking: reasoning text and tokens', async () => {
        const data = expectOk(
            'reasoning',
            await send(
                'reasoning',
                () =>
                    live().flash(REASONING_PROMPT, {
                        response_format: { type: 'json_object' },
                        max_tokens: 4000,
                        reasoning_effort: 'low',
                    }),
                describeOutput,
            ),
        );
        const json = data.json as { a?: unknown; b?: unknown };
        expect(Number(json.a)).toBe(31);
        expect(Number(json.b)).toBe(19);
        expect(data.reasoning ?? '').not.toBe('');
        expect(data.usage.reasoningTokens ?? 0).toBeGreaterThan(0);
        expect(data.settings.reasoning_effort).toBe('low');
    });

    it('tool call in thinking mode', async () => {
        const data = expectOk(
            'tool call',
            await send(
                'tool call',
                () =>
                    live().flash(WEATHER_MESSAGES, {
                        tools: TOOLS,
                        tool_choice: 'auto',
                        max_tokens: 4000,
                        reasoning_effort: 'low',
                    }),
                describeOutput,
            ),
        );
        const [call] = data.toolCalls ?? [];
        expect(call?.function.name).toBe('get_weather');
        expect(call?.id ?? '').not.toBe('');
        expect(String((JSON.parse(call?.function.arguments ?? '{}') as { city?: unknown }).city)).toContain('Rome');
        expect(data.finishReason).toBe('tool_calls');
        expect(data.reasoning ?? '').not.toBe('');
        expect(data.settings.tools).toEqual(['get_weather', 'get_time']);
        toolTurn = data;
    });

    it('answer from tool result: reasoning_content sent back', async () => {
        if (toolTurn === undefined) {
            throw new Error('needs the answer of the tool call test, which failed or did not run');
        }
        const results = (toolTurn.toolCalls ?? []).map((call) => toolMessage(call, WEATHER_RESULT));
        const messages = [...WEATHER_MESSAGES, assistantMessage(toolTurn), ...results];
        const data = expectOk(
            'tool answer',
            await send(
                'tool answer',
                () => live().flash(messages, { tools: TOOLS, max_tokens: 4000, reasoning_effort: 'low' }),
                describeOutput,
            ),
        );
        expect(data.text).toContain('17');
        expect(data.toolCalls).toBeUndefined();
    });

    it('generate worker: drain of a stop sequence job (done) and a truncated job (failed)', async () => {
        await expectGenerateWorker(
            live(),
            'flash',
            { stop: 'stop', truncated: 'length' },
            { reasoning_effort: 'none' },
        );
    });

    it('unknown model: HTTP error, not retryable', async () => {
        const result = await send('unknown model', () => live().missing('x', { max_tokens: 5 }), describeOutput);
        const error = expectError('unknown model', result, 'http');
        log('unknown model', `status ${error.status}`);
        expect([400, 404]).toContain(error.status ?? 0);
        expect(error.retryable).toBe(false);
    });

    it('1 ms attempt timeout halts with one limiter error', async () => {
        await expectTimeoutHalt('timeout', () =>
            createTestLlm(1).flash('Say hi.', { max_tokens: 5, reasoning_effort: 'none' }),
        );
    });
});
