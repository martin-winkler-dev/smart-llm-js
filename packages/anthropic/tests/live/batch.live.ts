// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

// Live (opt-in, multi-minute): Anthropic Message Batches via createLlm (env ANTHROPIC_API_KEY).
// Run: `bun run test:live anthropic-batch` from repo root (never run by `bun test`).
// Requests: 1 batch create, polls every 15 s, 1 results fetch (typically 6–22 in total, max 42 with cancel after
// 10 min); 2 billed messages on claude-haiku-5-5 at batch pricing.

import { afterAll, beforeAll, describe, expect, it } from 'bun:test';
import { createLlm, type LlmMessage } from '@smart-llm/core';
import { describeOutput, expectOk, isLive, LIVE_LIMITER, log, send } from '../../../core/tests/live/shared.js';
import { batchTiming } from '../../src/batch.js';
import { createAnthropicProvider } from '../../src/index.js';

// -------------------------------------------------------------------
// --- 1. Constants
// -------------------------------------------------------------------

/** Default model: cheapest current Claude. */
const MODEL = 'claude-haiku-5-5';

/** Suite runs when selected and env `ANTHROPIC_API_KEY` is set. */
const LIVE = isLive('anthropic-batch', ['ANTHROPIC_API_KEY']);

/** Original batch timing restored in `afterAll`. */
const ORIGINAL_TIMING = { ...batchTiming };

/** Abort deadline per call (adapter cancels batch on abort). */
const BATCH_MAX_WAIT_MS = 620_000;

/** Messages classifying invented word "blorf" (noun). */
const KIND_MESSAGES: LlmMessage[] = [
    { role: 'system', content: 'You classify invented English words by their role in a sentence.' },
    { role: 'developer', content: 'Answer only with the JSON object.' },
    { role: 'user', content: 'Sentence: "The children found a shiny blorf under the bridge."' },
];

// -------------------------------------------------------------------
// --- 2. Private Functions
// -------------------------------------------------------------------

/** Creates test LLM with Haiku 5.5 for batching (1 s collection window). */
function createTestLlm() {
    return createLlm({
        limiterOptions: LIVE_LIMITER,
        providers: {
            anthropic: {
                adapter: createAnthropicProvider({ timeoutMs: 60_000, batchWaitSec: 1 }),
                models: { haiku: { model: MODEL, capabilities: { json: true, batch: { supported: true } } } },
            },
        },
    });
}

describe.skipIf(!LIVE)('Anthropic Message Batches (live, opt-in)', () => {
    beforeAll(() => {
        batchTiming.pollMs = 15_000;
        batchTiming.maxPollMs = 600_000;
    });

    afterAll(() => {
        Object.assign(batchTiming, ORIGINAL_TIMING);
    });

    it('batch calls: two calls share one Message Batch, results by custom_id', async () => {
        const llm = createTestLlm();
        const startedAt = Date.now();
        const [pong, kind] = await Promise.all([
            send(
                'batch pong',
                () =>
                    llm.haiku('Reply with the single word: pong', {
                        batch: true,
                        max_tokens: 100,
                        signal: AbortSignal.timeout(BATCH_MAX_WAIT_MS),
                    }),
                describeOutput,
            ),
            send(
                'batch kind',
                () =>
                    llm.haiku(KIND_MESSAGES, {
                        response_format: {
                            type: 'json_schema',
                            json_schema: {
                                name: 'answer',
                                schema: {
                                    type: 'object',
                                    properties: { kind: { type: 'string', enum: ['noun', 'verb', 'adjective'] } },
                                    required: ['kind'],
                                },
                            },
                        },
                        batch: true,
                        max_tokens: 100,
                        signal: AbortSignal.timeout(BATCH_MAX_WAIT_MS),
                    }),
                describeOutput,
            ),
        ]);
        log('batch', `settled after ${Math.round((Date.now() - startedAt) / 1000)} s`);
        const pongData = expectOk('batch pong', pong);
        const kindData = expectOk('batch kind', kind);
        expect(pongData.text.toLowerCase()).toContain('pong');
        expect(kindData.json).toEqual({ kind: 'noun' });
        expect(pongData.settings.batch).toBe(true);
        expect(kindData.settings.batch).toBe(true);
    });
});
