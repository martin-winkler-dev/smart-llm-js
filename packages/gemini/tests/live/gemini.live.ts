// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

// Live: Gemini via createLlm on Developer API (`gemini`, env GEMINI_API_KEY) and Vertex AI
// (`gemini-vertex`, env GOOGLE_CLOUD_PROJECT + gcloud application-default credentials).
// Run: `bun run test:live gemini` or `bun run test:live gemini-vertex` from repo root (never run by `bun test`).
// Requests per provider: 6 on gemini-4-hydrogen (4 generate + 2-job worker), listModels, unknown model, embeddings
// on gemini-embedding-2 (Developer API: 2 document chunks + 1 worker; Vertex AI: 3 single docs + 1 worker), plus
// at most 1 in timeout test (1 ms attempt timeout on embedding model). No retries (`LIVE_LIMITER`).

import { describe, expect, it } from 'bun:test';
import { assistantMessage, createLlm, type LlmMessage, toolMessage } from '@smart-llm/core';
import { credentialsFile } from 'smart-genai';
import {
    CLASSIFY_SCHEMA,
    classifyMessages,
    closestIndex,
    DOCUMENTS,
    describeEmbedding,
    describeOutput,
    embedWithWorker,
    expectError,
    expectGenerateWorker,
    expectOk,
    expectTimeoutHalt,
    isLive,
    LIVE_LIMITER,
    QUERY,
    REASONING_PROMPT,
    REQUEST_TIMEOUT_MS,
    send,
    TOOLS,
    WEATHER_MESSAGES,
    WEATHER_RESULT,
} from '../../../core/tests/live/shared.js';
import { createGeminiProvider } from '../../src/index.js';

// -------------------------------------------------------------------
// --- 1. Types
// -------------------------------------------------------------------

/** Suite config for one Gemini backend. */
type Suite = { provider: string; title: string; vertex: boolean; live: boolean; embedInputs: number };

// -------------------------------------------------------------------
// --- 2. Constants
// -------------------------------------------------------------------

/** Generation model (20 free requests/day on free-tier keys). */
const MODEL = 'gemini-4-hydrogen';

/** Embedding model. */
const EMBED_MODEL = 'gemini-embedding-2';

/** Target embedding dimensions. */
const DIMENSIONS = 768;

/** Developer API and Vertex AI suites (Vertex AI embeds 1 text per `gemini-embedding-2` call). */
const SUITES: Suite[] = [
    {
        provider: 'gemini',
        title: 'Gemini Developer API (live)',
        vertex: false,
        live: isLive('gemini', ['GEMINI_API_KEY']),
        embedInputs: 2,
    },
    {
        provider: 'gemini-vertex',
        title: 'Gemini on Vertex AI (live)',
        vertex: true,
        live: isLive('gemini-vertex', ['GOOGLE_CLOUD_PROJECT'], [credentialsFile()]),
        embedInputs: 1,
    },
];

// -------------------------------------------------------------------
// --- 3. Private Functions
// -------------------------------------------------------------------

/** Creates test LLM with `hydrogen`, `vectors`, and unknown `missing` models. */
function createTestLlm(suite: Suite, timeoutMs: number) {
    return createLlm({
        limiterOptions: LIVE_LIMITER,
        providers: {
            gemini: {
                adapter: createGeminiProvider(suite.vertex ? { vertex: true, timeoutMs } : { timeoutMs }),
                models: {
                    hydrogen: {
                        model: MODEL,
                        capabilities: { images: true, tools: true, json: true, reasoning: { supported: true } },
                    },
                    vectors: {
                        model: EMBED_MODEL,
                        capabilities: { embeddings: { supported: true, maxInputs: suite.embedInputs } },
                    },
                    missing: { model: 'gemini-0-nope' },
                },
            },
        },
    });
}

for (const suite of SUITES) {
    describe.skipIf(!suite.live)(suite.title, () => {
        let cached: ReturnType<typeof createTestLlm> | undefined;
        /** Tool round-trip history populated by tool-call test and replayed by follow-up test. */
        let toolHistory: LlmMessage[] | undefined;

        /** Returns shared test LLM instance, created lazily. */
        function live(): ReturnType<typeof createTestLlm> {
            cached ??= createTestLlm(suite, REQUEST_TIMEOUT_MS);
            return cached;
        }

        it('listModels: model listed', async () => {
            const listed = expectOk(
                'listModels',
                await send(
                    'listModels',
                    () => live().listModels('gemini'),
                    (data) => `${data.length} models`,
                ),
            );
            const model = listed.find((info) => info.id === MODEL);
            expect(model).toBeDefined();
            if (!suite.vertex) {
                // Vertex AI returns publisher model IDs only
                expect(model?.inputTokenLimit ?? 0).toBeGreaterThan(0);
            }
        });

        it('system and developer messages, image, JSON schema (native), usage', async () => {
            const messages = await classifyMessages();
            const data = expectOk(
                'json',
                await send(
                    'json',
                    () =>
                        live().hydrogen(messages, {
                            response_format: {
                                type: 'json_schema',
                                json_schema: { name: 'answer', schema: CLASSIFY_SCHEMA },
                            },
                            reasoning_effort: 'none',
                            max_tokens: 2000,
                        }),
                    describeOutput,
                ),
            );
            const json = data.json as { kind?: unknown; word?: unknown };
            expect(json.kind).toBe('noun');
            expect(String(json.word).toUpperCase()).toBe('PELICAN');
            expect(data.finishReason).toBe('STOP');
            expect(data.usage.inputTokens ?? 0).toBeGreaterThan(0);
            expect(data.usage.outputTokens ?? 0).toBeGreaterThan(0);
            expect(data.settings).toMatchObject({ model: MODEL, jsonMode: 'native', reasoning_effort: 'none' });
            expect(data.attempts).toBe(1);
        });

        it('json_object with reasoning: reasoning text and tokens', async () => {
            const data = expectOk(
                'reasoning',
                await send(
                    'reasoning',
                    () =>
                        live().hydrogen(REASONING_PROMPT, {
                            response_format: { type: 'json_object' },
                            reasoning_effort: 'medium',
                            max_tokens: 8000,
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

        it('tool call with thought signature', async () => {
            const messages = [...WEATHER_MESSAGES];
            const data = expectOk(
                'tool call',
                await send(
                    'tool call',
                    () => live().hydrogen(messages, { tools: TOOLS, max_tokens: 4000 }),
                    describeOutput,
                ),
            );
            const [call] = data.toolCalls ?? [];
            expect(call?.function.name).toBe('get_weather');
            expect(String((JSON.parse(call?.function.arguments ?? '{}') as { city?: unknown }).city)).toContain('Rome');
            const google = call?.extra_content?.google as { thought_signature?: unknown } | undefined;
            expect(typeof google?.thought_signature).toBe('string');
            expect(data.settings.tools).toEqual(['get_weather', 'get_time']);
            messages.push(assistantMessage(data));
            for (const toolCall of data.toolCalls ?? []) {
                messages.push(toolMessage(toolCall, WEATHER_RESULT));
            }
            toolHistory = messages;
        });

        it('answer from tool result: signed history', async () => {
            if (toolHistory === undefined) {
                throw new Error('needs the history of the tool call test, which failed or did not run');
            }
            const messages = toolHistory;
            const data = expectOk(
                'tool answer',
                await send(
                    'tool answer',
                    () => live().hydrogen(messages, { tools: TOOLS, max_tokens: 4000 }),
                    describeOutput,
                ),
            );
            expect(data.text).toContain('17');
        });

        it('generate worker: drain of a stop sequence job (done) and a truncated job (failed)', async () => {
            await expectGenerateWorker(
                live(),
                'hydrogen',
                { stop: 'STOP', truncated: 'MAX_TOKENS' },
                { reasoning_effort: 'none' },
            );
        });

        it('unknown model: HTTP 404, not retryable', async () => {
            const result = await send('unknown model', () => live().missing('x', { max_tokens: 5 }), describeOutput);
            const error = expectError('unknown model', result, 'http', 404);
            expect(error.retryable).toBe(false);
        });

        it('embeddings: document chunks of maxInputs in order, query from the embed worker closest to its answer', async () => {
            const documents = expectOk(
                'embed documents',
                await send(
                    'embed documents',
                    () =>
                        live().embed({ model: 'vectors', input: DOCUMENTS, task: 'document', dimensions: DIMENSIONS }),
                    describeEmbedding,
                ),
            );
            expect(documents).toMatchObject({
                calls: Math.ceil(DOCUMENTS.length / suite.embedInputs),
                usage: { inputTokens: null },
            });
            expect(documents.embeddings).toHaveLength(DOCUMENTS.length);
            const query = await embedWithWorker(live(), 'vectors', {
                input: QUERY,
                task: 'query',
                dimensions: DIMENSIONS,
            });
            const [vector = []] = query.embeddings;
            expect(vector).toHaveLength(DIMENSIONS);
            expect(closestIndex('embed', vector, documents.embeddings)).toBe(2);
        });

        it('1 ms attempt timeout halts with one limiter error', async () => {
            await expectTimeoutHalt('timeout', () =>
                createTestLlm(suite, 1).embed({ model: 'vectors', input: QUERY, task: 'query' }),
            );
        });
    });
}
