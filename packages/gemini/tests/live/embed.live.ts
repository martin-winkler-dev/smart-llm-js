// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

// Live: embeddings on the Gemini Developer API with the free key in env GEMINI_API_KEY.
// Run with `bun run test:live:gemini` from the repository root; never part of `bun test`.
// T1: at most one request (1 ms timeout, usually aborted before the API answers).

import { describe, expect, it } from 'bun:test';
import { createLlm } from '@smart-llm/core';
import { createGeminiProvider } from '../../src/index.js';

// -------------------------------------------------------------------
// --- 1. Constants
// -------------------------------------------------------------------

/** API key from env; suite skipped without it. */
const API_KEY = process.env.GEMINI_API_KEY;

/** Test documents with section titles. */
const DOCUMENTS = [
    { text: 'The bakery opens at six and sells rye bread and croissants.', title: 'Shop' },
    { text: 'Mitochondria produce ATP through oxidative phosphorylation.', title: 'Cell biology' },
    { text: 'The striker scored twice in the second half of the final.', title: 'Sports' },
];

/** Test query corresponding to the second document. */
const QUERY = 'Which organelle makes the energy carrier of the cell?';

if (API_KEY === undefined || API_KEY === '') {
    console.warn('[live] GEMINI_API_KEY not set: Gemini embed live tests skipped');
}

/** Test LLM instance with Gemini embedding models; undefined without key. */
const llm = API_KEY
    ? createLlm({
          providers: {
              gemini: {
                  adapter: createGeminiProvider({ timeoutMs: 30_000 }),
                  models: {
                      embed1: { model: 'gemini-embedding-001', capabilities: { embeddings: true } },
                      embed2: { model: 'gemini-embedding-2', capabilities: { embeddings: true } },
                      embed2Pairs: {
                          model: 'gemini-embedding-2',
                          capabilities: { embeddings: { supported: true, maxInputs: 2 } },
                      },
                  },
              },
          },
      })
    : undefined;

// -------------------------------------------------------------------
// --- 2. Private Functions
// -------------------------------------------------------------------

/** Computes cosine similarity between two numeric vectors. */
function cosine(a: number[], b: number[]): number {
    let dot = 0;
    let normA = 0;
    let normB = 0;
    for (let index = 0; index < a.length; index++) {
        dot += (a[index] ?? 0) * (b[index] ?? 0);
        normA += (a[index] ?? 0) ** 2;
        normB += (b[index] ?? 0) ** 2;
    }
    return dot / Math.sqrt(normA * normB);
}

describe.skipIf(llm === undefined)('Gemini embeddings through createLlm (live, free key)', () => {
    const live = llm as NonNullable<typeof llm>;
    for (const model of ['embed1', 'embed2'] as const) {
        it(`${model}: ranks matching document closest for 768d embeddings`, async () => {
            // gemini-embedding-001 accepts one title per provider call; omit titles for batch
            const input = model === 'embed2' ? DOCUMENTS : DOCUMENTS.map((document) => document.text);
            const documents = await live.embed({ model, input, task: 'document', dimensions: 768 });
            const query = await live.embed({ model, input: QUERY, task: 'query', dimensions: 768 });
            expect(documents.ok && query.ok).toBe(true);
            if (!(documents.ok && query.ok)) {
                console.log(JSON.stringify([documents, query]));
                return;
            }
            expect(documents.data).toMatchObject({ calls: 1, usage: { inputTokens: null } });
            const [queryVector = []] = query.data.embeddings;
            expect(queryVector).toHaveLength(768);
            const scores = documents.data.embeddings.map((vector) => cosine(queryVector, vector));
            console.log(model, 'scores', scores.map((score) => score.toFixed(3)).join(' '));
            expect(scores.indexOf(Math.max(...scores))).toBe(1);
        }, 60_000);
    }

    it('splits into provider calls of maxInputs and keeps the input order', async () => {
        const whole = await live.embed({ model: 'embed2', input: DOCUMENTS, task: 'document', dimensions: 256 });
        const pairs = await live.embed({ model: 'embed2Pairs', input: DOCUMENTS, task: 'document', dimensions: 256 });
        expect(whole).toMatchObject({ ok: true, data: { calls: 1 } });
        expect(pairs).toMatchObject({ ok: true, data: { calls: 2 } });
        if (whole.ok && pairs.ok) {
            for (const [index, vector] of pairs.data.embeddings.entries()) {
                expect(cosine(vector, whole.data.embeddings[index] ?? [])).toBeGreaterThan(0.99);
            }
        }
    }, 60_000);
});

describe.skipIf(API_KEY === undefined || API_KEY === '')('Gemini embed attempt timeout (live)', () => {
    it('T1 1 ms attempt timeout locks the queue and halts with one limiter error', async () => {
        // backoff (5 s) above maxWaitMs (1 s): the first timeout halts the queue, one request at most
        const timeoutLlm = createLlm({
            limiterOptions: { maxRetries: 0, retryDelayMs: 5_000, maxRetryDelayMs: 5_000, maxWaitMs: 1_000 },
            providers: {
                gemini: {
                    adapter: createGeminiProvider({ timeoutMs: 1 }),
                    models: { embed2: { model: 'gemini-embedding-2', capabilities: { embeddings: true } } },
                },
            },
        });
        const result = await timeoutLlm.embed({ model: 'embed2', input: QUERY, task: 'query' });
        console.log(`[live] T1: ${result.ok ? 'unexpected ok' : JSON.stringify(result.error)}`);
        expect(result).toMatchObject({
            ok: false,
            error: {
                code: 'limiter',
                limiterCode: 'MAX_WAIT_EXCEEDED',
                retryable: false,
                attempts: 1,
                cause: { code: 'timeout', retryable: true },
            },
        });
    }, 60_000);
});
