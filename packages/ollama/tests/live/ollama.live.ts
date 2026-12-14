// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

// Live: local Ollama embeddings with bge-m3 (`ollama pull bge-m3`, default http://localhost:11434).
// Run: `bun run test:live ollama` from repo root (never run by `bun test`).
// Requests (local, free): capabilities check (model list + details) and 6 embedding calls (single call, 2 chunks,
// embed worker, shortened dimensions, unknown model).

import { describe, expect, it } from 'bun:test';
import { createLlm } from '@smart-llm/core';
import {
    closestIndex,
    cosine,
    DOCUMENTS,
    describeEmbedding,
    embedWithWorker,
    expectError,
    expectOk,
    isLive,
    LIVE_LIMITER,
    log,
    QUERY,
    send,
} from '../../../core/tests/live/shared.js';
import { createOllamaProvider, fetchOllamaCapabilities } from '../../src/index.js';

// -------------------------------------------------------------------
// --- 1. Constants
// -------------------------------------------------------------------

/** Embedding model (requires `ollama pull bge-m3`). */
const MODEL = 'bge-m3';

/** Suite runs when selected; no API key required. */
const LIVE = isLive('ollama');

/** Document texts (Ollama embeddings do not support titles). */
const TEXTS = DOCUMENTS.map((document) => document.text);

/** Lazily created test LLM. */
let cached: ReturnType<typeof createTestLlm> | undefined;

// -------------------------------------------------------------------
// --- 2. Private Functions
// -------------------------------------------------------------------

/** Creates test LLM with `bge` (default chunks), `bgePairs` (2 inputs per call), and unknown `gone`. */
function createTestLlm() {
    return createLlm({
        limiterOptions: LIVE_LIMITER,
        providers: {
            ollama: {
                adapter: createOllamaProvider(),
                models: {
                    bge: { model: MODEL, capabilities: { embeddings: true } },
                    bgePairs: { model: MODEL, capabilities: { embeddings: { supported: true, maxInputs: 2 } } },
                    gone: { model: 'no-such-model', capabilities: { embeddings: true } },
                },
            },
        },
    });
}

/** Returns shared test LLM instance. */
function live(): ReturnType<typeof createTestLlm> {
    cached ??= createTestLlm();
    return cached;
}

describe.skipIf(!LIVE)('Ollama embeddings (live, bge-m3)', () => {
    it('capabilities: bge-m3 reports embeddings', async () => {
        const capabilities = await fetchOllamaCapabilities();
        log(
            'capabilities',
            JSON.stringify(capabilities.ok ? capabilities.data[`${MODEL}:latest`] : capabilities.error),
        );
        expect(capabilities.ok && capabilities.data[`${MODEL}:latest`]).toEqual({ embeddings: true });
    });

    it('embeddings: one call and chunks of 2 give the same normalized vectors, query from the embed worker closest to its answer', async () => {
        const whole = expectOk(
            'embed one call',
            await send('embed one call', () => live().embed({ model: 'bge', input: TEXTS }), describeEmbedding),
        );
        const pairs = expectOk(
            'embed pairs',
            await send('embed pairs', () => live().embed({ model: 'bgePairs', input: TEXTS }), describeEmbedding),
        );
        expect(whole).toMatchObject({ calls: 1, attempts: 1, model: MODEL });
        expect(whole.usage.inputTokens ?? 0).toBeGreaterThan(0);
        expect(pairs.calls).toBe(2);
        for (const [index, vector] of pairs.embeddings.entries()) {
            expect(cosine(vector, whole.embeddings[index] ?? [])).toBeGreaterThan(0.999);
        }
        const query = await embedWithWorker(live(), 'bge', { input: QUERY });
        const [vector = []] = query.embeddings;
        expect(vector).toHaveLength(1024);
        expect(Math.hypot(...vector)).toBeCloseTo(1, 3);
        expect(closestIndex('embed', vector, whole.embeddings)).toBe(2);
    });

    it('dimensions shorten vectors; unknown model fails with HTTP 404', async () => {
        const shortened = expectOk(
            'dimensions',
            await send(
                'dimensions',
                () => live().embed({ model: 'bge', input: 'short', dimensions: 256 }),
                describeEmbedding,
            ),
        );
        expect(shortened.embeddings[0]).toHaveLength(256);
        const error = expectError(
            'unknown model',
            await send('unknown model', () => live().embed({ model: 'gone', input: 'x' }), describeEmbedding),
            'http',
            404,
        );
        expect(error.retryable).toBe(false);
    });
});
