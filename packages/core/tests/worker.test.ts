// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'bun:test';
import { createBucket, type LimiterError } from 'smart-limit';
import { createFakeClock } from 'smart-limit/testing';
import { imagePart } from '../src/images.js';
import { createLlm } from '../src/llm.js';
import type {
    LlmEmbedOutput,
    LlmError,
    LlmOutput,
    LlmProvider,
    LlmProviderEmbedOutput,
    LlmProviderEmbedRequest,
    LlmProviderError,
    LlmWorkerAttemptInfo,
    LlmWorkerBackoffInfo,
    LlmWorkerCommonOptions,
    LlmWorkerErrorContext,
    LlmWorkerJobInfo,
    LlmWorkerOptions,
    LlmWorkerSummary,
    Result,
} from '../src/types.js';
import { createLlmWorker, createLlmWorkerWithClock } from '../src/worker.js';
import { answer, createFakeProvider, FULL_SUPPORT, failure } from './fake-provider.js';

// -------------------------------------------------------------------
// --- 1. Types
// -------------------------------------------------------------------

/** Manually controllable promise for gating async test steps. */
type Deferred<T> = {
    promise: Promise<T>;
    resolve: (value: T) => void;
    reject: (reason?: unknown) => void;
};

// -------------------------------------------------------------------
// --- 2. Private Functions
// -------------------------------------------------------------------

/** Creates deferred promise with exposed resolve and reject handles. */
function deferred<T>(): Deferred<T> {
    let resolve!: (value: T) => void;
    let reject!: (reason?: unknown) => void;
    const promise = new Promise<T>((res, rej) => {
        resolve = res;
        reject = rej;
    });
    return { promise, resolve, reject };
}

/** Creates fake embedding provider recording requests with configurable replies. */
function createEmbedTestProvider(maxEmbedInputs = 2): LlmProvider & {
    requests: LlmProviderEmbedRequest[];
    reply(
        ...replies: ((
            req: LlmProviderEmbedRequest,
            signal: AbortSignal,
        ) =>
            | Promise<Result<LlmProviderEmbedOutput, LlmProviderError>>
            | Result<LlmProviderEmbedOutput, LlmProviderError>)[]
    ): void;
} {
    const requests: LlmProviderEmbedRequest[] = [];
    let replies: ((
        req: LlmProviderEmbedRequest,
        signal: AbortSignal,
    ) =>
        | Promise<Result<LlmProviderEmbedOutput, LlmProviderError>>
        | Result<LlmProviderEmbedOutput, LlmProviderError>)[] = [
        (req) => ({
            ok: true,
            data: {
                embeddings: req.input.map((item) => [item.text.length]),
                model: req.model,
                usage: { inputTokens: req.input.length * 3 },
                ms: 1,
            },
        }),
    ];
    return {
        ...createFakeProvider('embed-fake', { ...FULL_SUPPORT, embeddings: true }),
        maxEmbedInputs,
        requests,
        reply(...next) {
            replies = next;
        },
        async embed(request, { signal }) {
            requests.push(request);
            const next = replies.length > 1 ? (replies.shift() as (typeof replies)[number]) : replies[0];
            return next(request, signal);
        },
    };
}

describe('createLlmWorker', () => {
    describe('validation', () => {
        const provider = createEmbedTestProvider();
        const llm = createLlm({
            providers: {
                p: {
                    adapter: provider,
                    models: {
                        chat: { model: 'chat-id', capabilities: { json: true } },
                        vec: { model: 'vec-id', capabilities: { embeddings: { supported: true, maxInputs: 2 } } },
                    },
                },
            },
        });

        it('rejects non-Llm instances and invalid options', () => {
            expect(() => createLlmWorker({} as never, { model: 'chat', fetchJob: () => null })).toThrow(TypeError);
            expect(() => createLlmWorker(llm, null as never)).toThrow(TypeError);
            expect(() => createLlmWorker(llm, { model: 'chat', kind: 'batch' as never, fetchJob: () => null })).toThrow(
                TypeError,
            );
            expect(() => createLlmWorker(llm, { model: 'chat', unknownKey: 1 } as never)).toThrow(TypeError);
            expect(() => createLlmWorker(llm, { model: 'missing' as never, fetchJob: () => null })).toThrow(TypeError);
            expect(() => createLlmWorker(llm, { model: '', fetchJob: () => null } as never)).toThrow(TypeError);
            expect(() => createLlmWorker(llm, { model: 'chat', fetchJob: 'nope' as never })).toThrow(TypeError);
        });

        it('rejects embed worker on non-embed model and generate options on embed worker', () => {
            expect(() => createLlmWorker(llm, { kind: 'embed', model: 'chat', fetchJob: () => null })).toThrow(
                TypeError,
            );
            expect(() =>
                createLlmWorker(llm, {
                    kind: 'embed',
                    model: 'vec',
                    defaults: { temperature: 0 },
                    fetchJob: () => null,
                } as never),
            ).toThrow(TypeError);
            expect(() =>
                createLlmWorker(llm, {
                    kind: 'embed',
                    model: 'vec',
                    extra: { a: 1 },
                    fetchJob: () => null,
                } as never),
            ).toThrow(TypeError);
        });

        it('validates callbacks, numeric options, limiterOptions, defaults, and rejects clock', () => {
            const badCallbacks = ['onJobDone', 'onAttempt', 'onIdle', 'onHalt', 'onBackoff', 'onError'] as const;
            for (const key of badCallbacks) {
                expect(() => createLlmWorker(llm, { model: 'chat', fetchJob: () => null, [key]: 123 })).toThrow(
                    TypeError,
                );
            }
            expect(() => createLlmWorker(llm, { model: 'chat', fetchJob: () => null, concurrency: 0 })).toThrow(
                TypeError,
            );
            expect(() => createLlmWorker(llm, { model: 'chat', fetchJob: () => null, concurrency: 1.5 })).toThrow(
                TypeError,
            );
            expect(() => createLlmWorker(llm, { model: 'chat', fetchJob: () => null, maxBufferSize: 0 })).toThrow(
                TypeError,
            );
            expect(() => createLlmWorker(llm, { model: 'chat', fetchJob: () => null, timeoutMs: -1 })).toThrow(
                TypeError,
            );
            expect(() =>
                createLlmWorker(llm, { model: 'chat', fetchJob: () => null, limiterOptions: { maxRetries: -1 } }),
            ).toThrow(TypeError);
            expect(() =>
                createLlmWorker(llm, { model: 'chat', fetchJob: () => null, defaults: { max_tokens: 0 } }),
            ).toThrow(TypeError);
            expect(() =>
                createLlmWorker(llm, { model: 'chat', fetchJob: () => null, clock: {} as never } as never),
            ).toThrow(TypeError);
            expect(() => createLlmWorkerWithClock(llm, { model: 'chat', fetchJob: () => null }, {} as never)).toThrow(
                TypeError,
            );
        });
    });

    describe('generate and embed execution', () => {
        it('processes generate jobs with layered defaults, extra, schema validation, and merged TPM cost', async () => {
            const seenCosts: number[] = [];
            const costSpy = createBucket({
                reserve(cost) {
                    if (typeof cost.tokens === 'number') {
                        seenCosts.push(cost.tokens);
                    }
                    return undefined;
                },
            });
            const adapter = createFakeProvider('p', FULL_SUPPORT);
            adapter.reply(answer('{"kind":"noun"}'));

            const llm = createLlm({
                defaults: { temperature: 0.1, max_tokens: 100 },
                providers: {
                    p: {
                        adapter,
                        extra: { a: 1, b: 1 },
                        models: {
                            chat: {
                                model: 'm-id',
                                defaults: { top_p: 0.8 },
                                modelLimits: { buckets: [costSpy] },
                                capabilities: { json: true, batch: { supported: true, default: true } },
                                extra: { b: 2 },
                            },
                        },
                    },
                },
            });

            type DbRow = { id: number; prompt: string };
            const rows: DbRow[] = [{ id: 1, prompt: 'hello world!' }];
            const done: { job: DbRow; result: Result<LlmOutput, LlmError>; info: LlmWorkerJobInfo }[] = [];

            const worker = createLlmWorker<DbRow, 'chat'>(llm, {
                model: 'chat',
                defaults: { max_tokens: 42 },
                extra: { c: 3 },
                fetchJob() {
                    const row = rows.shift();
                    if (!row) {
                        return null;
                    }
                    return {
                        job: row,
                        input: row.prompt,
                        options: {
                            response_format: {
                                type: 'json_schema',
                                json_schema: {
                                    name: 'word',
                                    schema: {
                                        type: 'object',
                                        properties: { kind: { type: 'string', enum: ['noun', 'verb'] } },
                                        required: ['kind'],
                                    },
                                },
                            },
                            extra: { d: 4 },
                        },
                    };
                },
                onJobDone(job, result, info) {
                    done.push({ job, result, info });
                },
            });

            const summary = await worker.drain();
            expect(summary).toEqual({ ok: true, data: { done: 1, failed: 0, released: 0, stoppedBy: 'empty' } });
            expect(done).toHaveLength(1);
            expect(done[0]?.job).toEqual({ id: 1, prompt: 'hello world!' });
            expect(done[0]?.info.status).toBe('done');
            expect(done[0]?.info.reason).toBe('completed');
            expect(done[0]?.info.attempts).toBe(1);
            expect(done[0]?.result).toMatchObject({
                ok: true,
                data: {
                    name: 'chat',
                    provider: 'p',
                    json: { kind: 'noun' },
                    settings: { temperature: 0.1, top_p: 0.8, max_tokens: 42, extra: { a: 1, b: 2, c: 3, d: 4 } },
                },
            });
            // batch: true default on model is ignored by pull worker
            expect(adapter.calls[0]?.request.batch).toBeUndefined();
            // 12 chars / 4 = 3 + 42 (merged worker max_tokens) = 45
            expect(seenCosts).toEqual([45]);
        });

        it('processes embed jobs and isolates per-job validation errors without halting', async () => {
            const adapter = createEmbedTestProvider(2);
            const llm = createLlm({
                providers: {
                    p: {
                        adapter,
                        models: {
                            vec: { model: 'vec-id', capabilities: { embeddings: { supported: true, maxInputs: 2 } } },
                        },
                    },
                },
            });

            type EmbedRow = { id: string; input: string | { text: string; title?: string }[]; task?: 'document' };
            const rows: EmbedRow[] = [
                { id: 'ok-1', input: 'hello' },
                { id: 'too-many', input: [{ text: 'a' }, { text: 'b' }, { text: 'c' }] },
                { id: 'ok-2', input: [{ text: 'doc', title: 'T' }], task: 'document' },
            ];
            const results: { id: string; result: Result<LlmEmbedOutput, LlmError>; info: LlmWorkerJobInfo }[] = [];

            const worker = createLlmWorker<EmbedRow, 'vec'>(llm, {
                kind: 'embed',
                model: 'vec',
                fetchJob() {
                    const row = rows.shift();
                    if (!row) {
                        return null;
                    }
                    return { job: row, input: row.input, ...(row.task ? { task: row.task } : {}) };
                },
                onJobDone(job, result, info) {
                    results.push({ id: job.id, result, info });
                },
            });

            const summary = await worker.drain();
            expect(summary).toEqual({ ok: true, data: { done: 2, failed: 1, released: 0, stoppedBy: 'empty' } });
            expect(results.map((r) => [r.id, r.result.ok, r.info.reason, r.info.attempts])).toEqual([
                ['ok-1', true, 'completed', 1],
                ['too-many', false, 'error', 0],
                ['ok-2', true, 'completed', 1],
            ]);
            expect(results[1]?.result).toMatchObject({ ok: false, error: { code: 'invalid_request' } });
            expect(adapter.requests).toHaveLength(2);
        });

        it('isolates invalid generate job payloads (batch, signal, unsupported image) per job', async () => {
            const adapter = createFakeProvider('p', FULL_SUPPORT);
            const llm = createLlm({
                providers: { p: { adapter, models: { textOnly: 't-id' } } },
            });
            const jobs = [
                { id: 'batch', input: 'hi', options: { batch: true } },
                { id: 'signal', input: 'hi', options: { signal: new AbortController().signal } },
                { id: 'img', input: [imagePart(new Uint8Array([1, 2]), 'image/png')], options: {} },
                { id: 'good', input: 'valid', options: {} },
            ];
            let attemptCalls = 0;
            const done: { id: string; ok: boolean; code?: string; attempts: number }[] = [];

            const worker = createLlmWorker(llm, {
                model: 'textOnly',
                fetchJob() {
                    const next = jobs.shift();
                    return next ? { job: next, input: next.input, options: next.options as never } : null;
                },
                onAttempt() {
                    attemptCalls += 1;
                },
                onJobDone(job, result, info) {
                    done.push({
                        id: job.id,
                        ok: result.ok,
                        ...(result.ok ? {} : { code: result.error.code }),
                        attempts: info.attempts,
                    });
                },
            });

            const summary = await worker.drain();
            expect(summary).toEqual({ ok: true, data: { done: 1, failed: 3, released: 0, stoppedBy: 'empty' } });
            expect(attemptCalls).toBe(1);
            expect(done).toEqual([
                { id: 'batch', ok: false, code: 'invalid_request', attempts: 0 },
                { id: 'signal', ok: false, code: 'invalid_request', attempts: 0 },
                { id: 'img', ok: false, code: 'unsupported', attempts: 0 },
                { id: 'good', ok: true, attempts: 1 },
            ]);
        });
    });

    describe('pull semantics, slot timing, and live bucket sharing', () => {
        it('supports maxBufferSize: 1 (no over-claiming) and serializes fetchJob()', async () => {
            const clock = createFakeClock(0);
            let activeFetches = 0;
            let maxActiveFetches = 0;
            let fetchedCount = 0;
            const gate = deferred<Result<LlmOutput, LlmError>>();

            const llm = createLlm({
                providers: {
                    p: {
                        adapter: {
                            name: 'p',
                            supports: FULL_SUPPORT,
                            async generate(req) {
                                // Fast reply settles 100 tokens so subsequent jobs block on TPM
                                return {
                                    ok: true,
                                    data: {
                                        text: req.model,
                                        model: req.model,
                                        usage: { inputTokens: 90, outputTokens: 10, reasoningTokens: 0 },
                                        finishReason: 'stop',
                                        ms: 1,
                                    },
                                };
                            },
                        },
                        models: {
                            // TPM=100: after 1 job settles 100 tokens, next job blocks for 60s
                            chat: { model: 'm-id', modelLimits: { tpm: 100 } },
                        },
                    },
                },
            });

            const worker = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    concurrency: 10,
                    maxBufferSize: 1,
                    limiterOptions: { maxWaitMs: 120_000 },
                    async fetchJob() {
                        activeFetches += 1;
                        maxActiveFetches = Math.max(maxActiveFetches, activeFetches);
                        await Promise.resolve();
                        activeFetches -= 1;
                        fetchedCount += 1;
                        if (fetchedCount > 5) {
                            return null;
                        }
                        return { job: fetchedCount, input: 'hi', options: { max_tokens: 60 } };
                    },
                },
                clock,
            );

            const drainPromise = worker.drain();
            await clock.settle(Promise.resolve());
            // Job 1 settled 100 tokens; job 2 is buffered (maxBufferSize=1) on TPM, so jobs 3-5 stay unclaimed
            expect(fetchedCount).toBe(2);
            expect(maxActiveFetches).toBe(1);
            expect(worker.getStatus().buffered).toBe(1);

            await clock.advance(60_000);
            expect(fetchedCount).toBe(3);
            await clock.advance(60_000);
            await clock.advance(60_000);
            await clock.advance(60_000);
            const res = await drainPromise;
            expect(res).toEqual({ ok: true, data: { done: 5, failed: 0, released: 0, stoppedBy: 'empty' } });
            void gate;
        });

        it('holds concurrency slot until onJobDone() settles, even when it throws', async () => {
            const events: string[] = [];
            const doneGate = deferred<void>();
            let jobIndex = 0;

            const llm = createLlm({
                providers: {
                    p: {
                        adapter: createFakeProvider('p'),
                        models: { chat: { model: 'm-id', modelLimits: { concurrency: 1 } } },
                    },
                },
            });

            const errors: LlmWorkerErrorContext<number>[] = [];
            const worker = createLlmWorker<number, 'chat'>(llm, {
                model: 'chat',
                fetchJob() {
                    jobIndex += 1;
                    if (jobIndex > 2) {
                        return null;
                    }
                    events.push(`fetch:${jobIndex}`);
                    return { job: jobIndex, input: `msg ${jobIndex}` };
                },
                async onJobDone(job) {
                    events.push(`done-start:${job}`);
                    if (job === 1) {
                        await doneGate.promise;
                        events.push(`done-end:${job}`);
                        throw new Error('db boom');
                    }
                    events.push(`done-end:${job}`);
                },
                onError(_err, ctx) {
                    errors.push(ctx);
                },
            });

            const drainPromise = worker.drain();
            await new Promise((r) => setTimeout(r, 20));
            // Job 1 is still inside onJobDone; job 2 must not be fetched yet
            expect(events).toEqual(['fetch:1', 'done-start:1']);
            expect(worker.getStatus().finishing).toBe(1);

            doneGate.resolve();
            const res = await drainPromise;
            expect(res).toEqual({ ok: true, data: { done: 2, failed: 0, released: 0, stoppedBy: 'empty' } });
            expect(events).toEqual(['fetch:1', 'done-start:1', 'done-end:1', 'fetch:2', 'done-start:2', 'done-end:2']);
            expect(errors).toEqual([{ source: 'onJobDone', job: 1 }]);
        });

        it('shares live concurrency and rate buckets with push calls and sibling models', async () => {
            let active = 0;
            let maxActive = 0;
            const gate1 = deferred<void>();
            const gate2 = deferred<void>();

            const adapter: LlmProvider = {
                name: 'p',
                supports: FULL_SUPPORT,
                async generate(req) {
                    active += 1;
                    maxActive = Math.max(maxActive, active);
                    if (req.model === 'm1') {
                        await gate1.promise;
                    } else {
                        await gate2.promise;
                    }
                    active -= 1;
                    return {
                        ok: true,
                        data: {
                            text: 'ok',
                            model: req.model,
                            usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                            finishReason: 'stop',
                            ms: 1,
                        },
                    };
                },
            };

            const llm = createLlm({
                providers: {
                    p: {
                        adapter,
                        sharedLimits: { concurrency: 2 },
                        models: {
                            m1: { model: 'm1', modelLimits: { concurrency: 1 } },
                            m2: { model: 'm2' },
                        },
                    },
                },
            });

            let pulled = 0;
            const worker = createLlmWorker(llm, {
                model: 'm1',
                concurrency: 5, // capped to min(5, model=1, provider=2) = 1
                fetchJob() {
                    pulled += 1;
                    return pulled <= 1 ? { job: pulled, input: 'from-worker' } : null;
                },
            });

            const workerPromise = worker.drain();
            await new Promise((r) => setTimeout(r, 15));
            // m1 worker holds 1 m1 slot and 1 provider slot; push to m1 must wait
            const pushM1 = llm.generate({ model: 'm1', messages: [{ role: 'user', content: 'push-m1' }] });
            const pushM2 = llm.generate({ model: 'm2', messages: [{ role: 'user', content: 'push-m2' }] });
            await new Promise((r) => setTimeout(r, 15));
            // m2 runs (provider concurrency 2); pushM1 waits (m1 concurrency 1)
            expect(active).toBe(2);
            expect(maxActive).toBe(2);

            gate1.resolve();
            gate2.resolve();
            const [wRes, p1Res, p2Res] = await Promise.all([workerPromise, pushM1, pushM2]);
            expect(wRes.ok && p1Res.ok && p2Res.ok).toBe(true);
            expect(maxActive).toBe(2);
        });

        it('shares live embedConcurrencyBucket with push llm.embed()', async () => {
            const embedGate = deferred<void>();
            let active = 0;
            let maxActive = 0;

            const base = createEmbedTestProvider(2);
            const adapter: LlmProvider = {
                ...base,
                async embed(req) {
                    active += 1;
                    maxActive = Math.max(maxActive, active);
                    await embedGate.promise;
                    active -= 1;
                    return {
                        ok: true,
                        data: { embeddings: [[1]], model: req.model, usage: { inputTokens: 1 }, ms: 1 },
                    };
                },
            };

            const llm = createLlm({
                providers: {
                    p: {
                        adapter,
                        models: {
                            vec: { model: 'v', modelLimits: { concurrency: 1 }, capabilities: { embeddings: true } },
                        },
                    },
                },
            });

            let pulled = 0;
            const worker = createLlmWorker(llm, {
                kind: 'embed',
                model: 'vec',
                fetchJob() {
                    pulled += 1;
                    return pulled <= 1 ? { job: pulled, input: 'hello' } : null;
                },
            });

            const wPromise = worker.drain();
            await new Promise((r) => setTimeout(r, 15));
            const pushEmbed = llm.embed({ model: 'vec', input: 'world' });
            await new Promise((r) => setTimeout(r, 15));
            expect(active).toBe(1);
            expect(maxActive).toBe(1);

            embedGate.resolve();
            const [wRes, eRes] = await Promise.all([wPromise, pushEmbed]);
            expect(wRes.ok && eRes.ok).toBe(true);
            expect(maxActive).toBe(1);
        });
    });

    describe('lifecycles: drain vs daemon start/wake/stop/whenIdle', () => {
        it('wake() after drain() does not start a dangling run', async () => {
            const llm = createLlm({
                providers: { p: { adapter: createFakeProvider('p'), models: { chat: 'm' } } },
            });
            let fetches = 0;
            const worker = createLlmWorker(llm, {
                model: 'chat',
                fetchJob() {
                    fetches += 1;
                    return null;
                },
            });
            expect(await worker.drain()).toEqual({
                ok: true,
                data: { done: 0, failed: 0, released: 0, stoppedBy: 'empty' },
            });
            expect(fetches).toBe(1);
            const status = worker.wake();
            expect(status.mode).toBe('idle');
            await new Promise((r) => setTimeout(r, 20));
            expect(fetches).toBe(1);
        });

        it('daemon stays alive across idle cycles, handles wake() during fetchJob, and accumulates summary', async () => {
            const llm = createLlm({
                providers: { p: { adapter: createFakeProvider('p'), models: { chat: 'm' } } },
            });

            const queue: number[] = [1];
            const fetchGate = deferred<void>();
            let fetchCount = 0;
            let idleCount = 0;
            const processed: number[] = [];

            const worker = createLlmWorker<number, 'chat'>(llm, {
                model: 'chat',
                async fetchJob() {
                    fetchCount += 1;
                    if (fetchCount === 2) {
                        // Hold fetchJob() so wake() fires before it returns null
                        await fetchGate.promise;
                    }
                    const next = queue.shift();
                    return next === undefined ? null : { job: next, input: `job ${next}` };
                },
                onJobDone(job) {
                    processed.push(job);
                },
                onIdle() {
                    idleCount += 1;
                },
            });

            const daemonPromise = worker.start();
            // Concurrent start()/drain() returns ALREADY_RUNNING
            expect(await worker.start()).toMatchObject({ ok: false, error: { code: 'ALREADY_RUNNING' } });
            expect(await worker.drain()).toMatchObject({ ok: false, error: { code: 'ALREADY_RUNNING' } });

            await new Promise((r) => setTimeout(r, 20));
            // fetchCount === 2 is in flight; enqueue job 2 and wake() before it resolves null
            queue.push(2);
            worker.wake();
            fetchGate.resolve();

            await worker.whenIdle();
            expect(processed).toEqual([1, 2]);
            expect(idleCount).toBe(1);
            expect(worker.isIdle()).toBe(true);
            expect(worker.getStatus()).toMatchObject({ state: 'idle', mode: 'daemon' });

            // Wake again for batch 2
            queue.push(3);
            worker.wake();
            await worker.whenIdle();
            expect(processed).toEqual([1, 2, 3]);
            expect(idleCount).toBe(2);

            const summary = await worker.stop();
            expect(summary).toEqual({ ok: true, data: { done: 3, failed: 0, released: 0, stoppedBy: 'stop' } });
            expect(await daemonPromise).toEqual(summary);
            expect(worker.getStatus()).toMatchObject({ state: 'stopped', mode: 'idle', lastStoppedBy: 'stop' });
        });

        it('graceful stop() finishes in-flight call and releases buffered job; stop({ abort: true }) aborts', async () => {
            const clock = createFakeClock(0);
            const inFlightGate = deferred<void>();
            const doneEvents: { id: number; status: string; reason: string; code?: string }[] = [];

            const llm = createLlm({
                providers: {
                    p: {
                        adapter: {
                            name: 'p',
                            supports: FULL_SUPPORT,
                            async generate(_req, { signal }) {
                                if (signal.aborted) {
                                    return {
                                        ok: false,
                                        error: { code: 'aborted', message: 'Aborted', retryable: false },
                                    };
                                }
                                await Promise.race([
                                    inFlightGate.promise,
                                    new Promise<void>((resolve) =>
                                        signal.addEventListener('abort', () => resolve(), { once: true }),
                                    ),
                                ]);
                                if (signal.aborted) {
                                    return {
                                        ok: false,
                                        error: { code: 'aborted', message: 'Aborted', retryable: false },
                                    };
                                }
                                return {
                                    ok: true,
                                    data: {
                                        text: 'ok',
                                        model: 'm',
                                        usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                                        finishReason: 'stop',
                                        ms: 1,
                                    },
                                };
                            },
                        },
                        // TPM=100 lets job 1 start while job 2 buffers (maxBufferSize=1) on TPM
                        models: { chat: { model: 'm', modelLimits: { tpm: 100 } } },
                    },
                },
            });

            // 1. Graceful stop
            let id1 = 0;
            const w1 = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    fetchJob() {
                        id1 += 1;
                        return id1 <= 2 ? { job: id1, input: 'hi', options: { max_tokens: 60 } } : null;
                    },
                    onJobDone(job, res, info) {
                        doneEvents.push({
                            id: job,
                            status: info.status,
                            reason: info.reason,
                            ...(res.ok ? {} : { code: res.error.code }),
                        });
                    },
                },
                clock,
            );

            const d1 = w1.drain();
            await clock.settle(Promise.resolve());
            const stop1 = w1.stop();
            await clock.settle(Promise.resolve());
            // Buffered job 2 released immediately with reason 'stopped'
            expect(doneEvents).toEqual([{ id: 2, status: 'released', reason: 'stopped', code: 'limiter' }]);
            inFlightGate.resolve();
            expect(await stop1).toEqual({ ok: true, data: { done: 1, failed: 0, released: 1, stoppedBy: 'stop' } });
            await d1;
            expect(doneEvents).toEqual([
                { id: 2, status: 'released', reason: 'stopped', code: 'limiter' },
                { id: 1, status: 'done', reason: 'completed' },
            ]);

            // 2. Abort stop({ abort: true })
            const gate2 = deferred<void>();
            const done2: { id: number; status: string; reason: string; code?: string }[] = [];
            const llm2 = createLlm({
                providers: {
                    p: {
                        adapter: {
                            name: 'p',
                            supports: FULL_SUPPORT,
                            async generate(_req, { signal }) {
                                await new Promise<void>((resolve) => {
                                    if (signal.aborted) {
                                        resolve();
                                    } else {
                                        signal.addEventListener('abort', () => resolve(), { once: true });
                                    }
                                    void gate2.promise.then(resolve);
                                });
                                return signal.aborted
                                    ? { ok: false, error: { code: 'aborted', message: 'Aborted', retryable: false } }
                                    : answer('ok')({ request: { model: 'm', messages: [] }, extra: {} });
                            },
                        },
                        models: { chat: 'm' },
                    },
                },
            });
            let id2 = 0;
            const w2 = createLlmWorker(llm2, {
                model: 'chat',
                fetchJob() {
                    id2 += 1;
                    return id2 <= 1 ? { job: id2, input: 'hi' } : null;
                },
                onJobDone(job, res, info) {
                    done2.push({
                        id: job,
                        status: info.status,
                        reason: info.reason,
                        ...(res.ok ? {} : { code: res.error.code }),
                    });
                },
            });
            const d2 = w2.drain();
            await new Promise((r) => setTimeout(r, 15));
            const stop2 = await w2.stop({ abort: true });
            await d2;
            expect(stop2).toEqual({ ok: true, data: { done: 0, failed: 0, released: 1, stoppedBy: 'stop' } });
            expect(done2).toEqual([{ id: 1, status: 'released', reason: 'aborted', code: 'aborted' }]);
        });
    });

    describe('retries, 429 backoff, timeoutMs, maxWaitMs, COST_EXCEEDS_LIMIT, and error hooks', () => {
        it('tracks 429 backoff, probing, maxWaitMs halt, and force recovery', async () => {
            const clock = createFakeClock(1_000);
            const adapter = createFakeProvider('p');
            adapter.reply(
                failure({ code: 'rate_limited', message: '429', retryable: true, status: 429, retryAfterMs: 5_000 }),
            );

            const llm = createLlm({
                providers: { p: { adapter, models: { chat: 'm' } } },
            });

            const attempts: LlmWorkerAttemptInfo[] = [];
            const backoffs: LlmWorkerBackoffInfo[] = [];
            const halts: LimiterError[] = [];
            const done: LlmWorkerJobInfo[] = [];
            let fetches = 0;

            const worker = createLlmWorkerWithClock<number, 'chat'>(
                llm,
                {
                    model: 'chat',
                    limiterOptions: { maxWaitMs: 3_000 },
                    fetchJob() {
                        fetches += 1;
                        return fetches <= 1 ? { job: fetches, input: 'hi' } : null;
                    },
                    onAttempt(_job, info) {
                        attempts.push(info);
                    },
                    onBackoff(info) {
                        backoffs.push(info);
                    },
                    onHalt(err) {
                        halts.push(err);
                    },
                    onJobDone(_job, _res, info) {
                        done.push(info);
                    },
                },
                clock,
            );

            const res = await worker.drain();
            expect(res).toEqual({
                ok: true,
                data: { done: 0, failed: 0, released: 1, stoppedBy: 'max_wait_exceeded' },
            });
            expect(halts.map((h) => h.code)).toEqual(['MAX_WAIT_EXCEEDED']);
            expect(done[0]).toMatchObject({ status: 'released', reason: 'max_wait_exceeded', attempts: 1 });
            expect(worker.getStatus().state).toBe('halted');

            // Probe recovers after 429 backoff within maxWaitMs (2_000 < 3_000)
            adapter.reply(
                failure({ code: 'rate_limited', message: '429', retryable: true, status: 429, retryAfterMs: 2_000 }),
                answer('recovered'),
            );
            fetches = 0;
            const res2Promise = worker.drain({ force: true });
            await clock.settle(Promise.resolve());
            expect(backoffs).toHaveLength(1);
            expect(backoffs[0]?.waitMs).toBe(2_000);
            expect(worker.getStatus().state).toBe('backoff');
            // Backoff pauses further fetchJob() calls
            const fetchesDuringBackoff = fetches;
            await clock.advance(1_000);
            expect(fetches).toBe(fetchesDuringBackoff);

            await clock.advance(1_000);
            const res2 = await res2Promise;
            expect(res2).toEqual({ ok: true, data: { done: 1, failed: 0, released: 0, stoppedBy: 'empty' } });
            expect(attempts.some((a) => a.willRetry)).toBe(true);
        });

        it('applies per-attempt timeoutMs, COST_EXCEEDS_LIMIT, and tracks waitMs/attemptMs', async () => {
            const clock = createFakeClock(0);
            const adapter: LlmProvider = {
                name: 'p',
                supports: FULL_SUPPORT,
                async generate(_req, { signal }) {
                    await new Promise<void>((resolve) => {
                        signal.addEventListener('abort', () => resolve(), { once: true });
                    });
                    return { ok: false, error: { code: 'timeout', message: 'timed out', retryable: true } };
                },
            };

            const llm = createLlm({
                providers: {
                    p: {
                        adapter,
                        models: { chat: { model: 'm', modelLimits: { tpm: 50 } } },
                    },
                },
            });

            const done: { id: number; status: string; reason: string; waitMs: number; attemptMs: number }[] = [];
            let idx = 0;
            const worker = createLlmWorkerWithClock<number, 'chat'>(
                llm,
                {
                    model: 'chat',
                    timeoutMs: 100,
                    limiterOptions: { maxRetries: 1, maxWaitMs: 50 },
                    fetchJob() {
                        idx += 1;
                        if (idx === 1) {
                            return { job: 1, input: 'huge', options: { max_tokens: 100 } }; // exceeds tpm 50
                        }
                        if (idx === 2) {
                            return { job: 2, input: 'ok', options: { max_tokens: 1 } };
                        }
                        return null;
                    },
                    onJobDone(job, _res, info) {
                        done.push({
                            id: job,
                            status: info.status,
                            reason: info.reason,
                            waitMs: info.waitMs,
                            attemptMs: info.attemptMs,
                        });
                    },
                },
                clock,
            );

            const drainPromise = worker.drain();
            await clock.settle(Promise.resolve());
            // Job 1 failed with COST_EXCEEDS_LIMIT; Job 2 is in flight with timeoutMs=100
            expect(done).toEqual([{ id: 1, status: 'failed', reason: 'cost_exceeds_limit', waitMs: 0, attemptMs: 0 }]);

            await clock.advance(100);
            const res = await drainPromise;
            // Job 2 timed out -> backoff_global -> min lock 1000ms > maxWaitMs 50ms -> max_wait_exceeded
            expect(res).toEqual({
                ok: true,
                data: { done: 0, failed: 1, released: 1, stoppedBy: 'max_wait_exceeded' },
            });
            expect(done[1]).toMatchObject({ id: 2, status: 'released', reason: 'max_wait_exceeded', attemptMs: 100 });
        });

        it('halts cleanly on fetchJob() throw or malformed return and reports to onError & onHalt', async () => {
            const llm = createLlm({
                providers: { p: { adapter: createFakeProvider('p'), models: { chat: 'm' } } },
            });

            const errors: LlmWorkerErrorContext<unknown>[] = [];
            const halts: LimiterError[] = [];

            const w1 = createLlmWorker(llm, {
                model: 'chat',
                fetchJob() {
                    throw new Error('db connection lost');
                },
                onError(_err, ctx) {
                    errors.push(ctx);
                },
                onHalt(err) {
                    halts.push(err);
                },
            });

            const r1 = await w1.drain();
            expect(r1).toMatchObject({ ok: false, error: { code: 'FETCH_FAILED' } });
            expect(errors).toEqual([{ source: 'fetchJob' }]);
            expect(halts.map((h) => h.code)).toEqual(['FETCH_FAILED']);
            expect(w1.getStatus().state).toBe('halted');

            const w2 = createLlmWorker(llm, {
                model: 'chat',
                fetchJob() {
                    return { notJob: 1 } as never;
                },
            });
            expect(await w2.drain()).toMatchObject({ ok: false, error: { code: 'FETCH_FAILED' } });
        });

        it('handles wake() and stop() inside onIdle(), and escalating stop() to stop({ abort: true })', async () => {
            const llm = createLlm({
                providers: { p: { adapter: createFakeProvider('p'), models: { chat: 'm' } } },
            });
            const queue: number[] = [1];
            const processed: number[] = [];
            let idleCalls = 0;

            const worker = createLlmWorker(llm, {
                model: 'chat',
                fetchJob() {
                    const next = queue.shift();
                    return next === undefined ? null : { job: next, input: `j${next}` };
                },
                onJobDone(job) {
                    processed.push(job);
                },
                onIdle() {
                    idleCalls += 1;
                    if (idleCalls === 1) {
                        queue.push(2);
                        worker.wake();
                    } else {
                        void worker.stop();
                    }
                },
            });

            const summary = await worker.start();
            expect(summary).toEqual({ ok: true, data: { done: 2, failed: 0, released: 0, stoppedBy: 'stop' } });
            expect(processed).toEqual([1, 2]);
            expect(idleCalls).toBe(2);

            // Escalating graceful stop() to stop({ abort: true })
            const gate = deferred<void>();
            const escalDone: { status: string; reason: string }[] = [];
            const llmAbort = createLlm({
                providers: {
                    p: {
                        adapter: {
                            name: 'p',
                            supports: FULL_SUPPORT,
                            async generate(_req, { signal }) {
                                await new Promise<void>((resolve) => {
                                    if (signal.aborted) {
                                        resolve();
                                    } else {
                                        signal.addEventListener('abort', () => resolve(), { once: true });
                                    }
                                    void gate.promise.then(resolve);
                                });
                                return signal.aborted
                                    ? { ok: false, error: { code: 'aborted', message: 'Aborted', retryable: false } }
                                    : answer('ok')({ request: { model: 'm', messages: [] }, extra: {} });
                            },
                        },
                        models: { chat: 'm' },
                    },
                },
            });
            let sent = false;
            const wEsc = createLlmWorker(llmAbort, {
                model: 'chat',
                fetchJob() {
                    if (sent) {
                        return null;
                    }
                    sent = true;
                    return { job: 1, input: 'hi' };
                },
                onJobDone(_job, _res, info) {
                    escalDone.push({ status: info.status, reason: info.reason });
                },
            });
            const dEsc = wEsc.drain();
            await new Promise((r) => setTimeout(r, 15));
            const graceful = wEsc.stop();
            const hard = wEsc.stop({ abort: true });
            expect(await hard).toEqual({ ok: true, data: { done: 0, failed: 0, released: 1, stoppedBy: 'stop' } });
            expect(await graceful).toEqual(await dEsc);
            expect(escalDone).toEqual([{ status: 'released', reason: 'aborted' }]);
        });

        it('handles retry_backoff exhaustion, slot release while sleeping with maxBufferSize > 1, and waitMs/attemptMs', async () => {
            const clock = createFakeClock(0);
            const adapter: LlmProvider = {
                name: 'p',
                supports: FULL_SUPPORT,
                async generate(req) {
                    const text = typeof req.messages[0]?.content === 'string' ? req.messages[0].content : '';
                    if (text === 'slow-fail') {
                        await new Promise<void>((resolve) => {
                            clock.setTimeout(resolve, 25);
                        });
                        return {
                            ok: false,
                            error: { code: 'http', status: 408, message: 'retryable', retryable: true },
                        };
                    }
                    await new Promise<void>((resolve) => {
                        clock.setTimeout(resolve, 10);
                    });
                    return {
                        ok: true,
                        data: {
                            text: 'ok',
                            model: 'm',
                            usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                            finishReason: 'stop',
                            ms: 10,
                        },
                    };
                },
            };

            const llm = createLlm({
                providers: { p: { adapter, models: { chat: 'm' } } },
            });

            const jobs = ['slow-fail', 'fast-ok'];
            const attemptLogs: { job: string; attempt: number; willRetry: boolean }[] = [];
            const doneLogs: {
                job: string;
                status: string;
                reason: string;
                attempts: number;
                attemptMs: number;
                waitMs: number;
            }[] = [];

            const worker = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    concurrency: 1,
                    maxBufferSize: 2,
                    limiterOptions: { maxRetries: 1, retryDelayMs: 100 },
                    fetchJob() {
                        const next = jobs.shift();
                        return next === undefined ? null : { job: next, input: next };
                    },
                    onAttempt(job, info) {
                        attemptLogs.push({ job, attempt: info.attempt, willRetry: info.willRetry });
                    },
                    onJobDone(job, _res, info) {
                        doneLogs.push({
                            job,
                            status: info.status,
                            reason: info.reason,
                            attempts: info.attempts,
                            attemptMs: info.attemptMs,
                            waitMs: info.waitMs,
                        });
                    },
                },
                clock,
            );

            const p = worker.drain();
            await clock.advance(25); // slow-fail attempt 1 finishes (25ms), enters 100ms retry_backoff, releases slot
            await clock.advance(10); // fast-ok runs while slow-fail sleeps
            expect(doneLogs).toEqual([
                { job: 'fast-ok', status: 'done', reason: 'completed', attempts: 1, attemptMs: 10, waitMs: 0 },
            ]);

            await clock.advance(90); // 10 + 90 = 100ms backoff expires -> slow-fail attempt 2 starts
            await clock.advance(25); // slow-fail attempt 2 finishes -> RETRIES_EXHAUSTED
            const summary = await p;
            expect(summary).toEqual({ ok: true, data: { done: 1, failed: 1, released: 0, stoppedBy: 'empty' } });
            expect(attemptLogs).toEqual([
                { job: 'slow-fail', attempt: 1, willRetry: true },
                { job: 'fast-ok', attempt: 1, willRetry: false },
                { job: 'slow-fail', attempt: 2, willRetry: false },
            ]);
            expect(doneLogs[1]).toEqual({
                job: 'slow-fail',
                status: 'failed',
                reason: 'error',
                attempts: 2,
                attemptMs: 50,
                waitMs: 100,
            });
        });

        it('defaults concurrency to 5 when only rpm/tpm are configured, forwards callback errors to onError, and infers types', async () => {
            let active = 0;
            let maxActive = 0;
            const gate = deferred<void>();
            const llm = createLlm({
                providers: {
                    p: {
                        adapter: {
                            name: 'p',
                            supports: FULL_SUPPORT,
                            async generate() {
                                active += 1;
                                maxActive = Math.max(maxActive, active);
                                await gate.promise;
                                active -= 1;
                                return {
                                    ok: true,
                                    data: {
                                        text: 'ok',
                                        model: 'm',
                                        usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                                        finishReason: 'stop',
                                        ms: 1,
                                    },
                                };
                            },
                        },
                        models: { chat: { model: 'm', modelLimits: { rpm: 1_000 } } },
                    },
                },
            });

            let count = 0;
            const errorSources: string[] = [];
            // No explicit <J, M> generic arguments: TypeScript infers M='chat' and J={ id: number }
            const worker = createLlmWorker(llm, {
                model: 'chat',
                fetchJob() {
                    count += 1;
                    return count <= 7 ? { job: { id: count }, input: 'hi' } : null;
                },
                onAttempt() {
                    throw new Error('attempt hook failed');
                },
                onIdle() {
                    throw new Error('idle hook failed');
                },
                onJobDone(job, result) {
                    const id: number = job.id;
                    if (result.ok) {
                        const text: string = result.data.text;
                        void text;
                    }
                    void id;
                },
                onError(_err, ctx) {
                    errorSources.push(ctx.source);
                },
            });

            const p = worker.start();
            await new Promise((r) => setTimeout(r, 20));
            expect(maxActive).toBe(5);
            gate.resolve();
            await worker.whenIdle();
            expect(await worker.stop()).toEqual({
                ok: true,
                data: { done: 7, failed: 0, released: 0, stoppedBy: 'stop' },
            });
            await p;
            expect(errorSources.filter((s) => s === 'onAttempt')).toHaveLength(7);
            expect(errorSources.filter((s) => s === 'onIdle')).toHaveLength(1);
        });

        it('handles timeoutMs with real-adapter aborted mapping without slot deadlock and recovers on probe', async () => {
            const clock = createFakeClock(0);
            let callCount = 0;
            const adapter: LlmProvider = {
                name: 'p',
                supports: FULL_SUPPORT,
                async generate(_req, { signal }) {
                    callCount += 1;
                    if (callCount === 1) {
                        await new Promise<void>((resolve) => {
                            signal.addEventListener('abort', () => resolve(), { once: true });
                        });
                        // Real adapters (openai-compatible, anthropic, gemini) map aborted signal to non-retryable aborted
                        return { ok: false, error: { code: 'aborted', message: 'Request aborted', retryable: false } };
                    }
                    return {
                        ok: true,
                        data: {
                            text: 'recovered',
                            model: 'm',
                            usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                            finishReason: 'stop',
                            ms: 1,
                        },
                    };
                },
            };

            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });
            const attempts: LlmWorkerAttemptInfo[] = [];
            const backoffs: LlmWorkerBackoffInfo[] = [];
            const done: { id: number; status: string; reason: string; text?: string }[] = [];
            let idx = 0;

            const worker = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    concurrency: 1,
                    timeoutMs: 100,
                    limiterOptions: { maxWaitMs: 5_000, retryDelayMs: 1_000 },
                    fetchJob() {
                        idx += 1;
                        return idx <= 2 ? { job: idx, input: `job ${idx}` } : null;
                    },
                    onAttempt(_job, info) {
                        attempts.push(info);
                    },
                    onBackoff(info) {
                        backoffs.push(info);
                    },
                    onJobDone(job, res, info) {
                        done.push({
                            id: job,
                            status: info.status,
                            reason: info.reason,
                            ...(res.ok ? { text: res.data.text } : {}),
                        });
                    },
                },
                clock,
            );

            const p = worker.drain();
            await clock.advance(100); // Timeout on job 1 -> backoff_global (1000ms), slot released
            expect(backoffs).toHaveLength(1);
            expect(backoffs[0]?.error.code).toBe('timeout');
            expect(attempts[0]).toMatchObject({ attempt: 1, willRetry: true, error: { code: 'timeout' } });

            await clock.advance(1_000); // Probe succeeds -> job 2 runs with freed slot
            const summary = await p;
            expect(summary).toEqual({ ok: true, data: { done: 2, failed: 0, released: 0, stoppedBy: 'empty' } });
            expect(done).toEqual([
                { id: 1, status: 'done', reason: 'completed', text: 'recovered' },
                { id: 2, status: 'done', reason: 'completed', text: 'recovered' },
            ]);
        });

        it('reports willRetry for maxWaitMs, retryAfterMs: 0, and sibling halt', async () => {
            const clock = createFakeClock(0);
            const adapter = createFakeProvider('p');
            // 1. backoff_global exceeding maxWaitMs -> willRetry: false
            adapter.reply(
                failure({ code: 'rate_limited', message: '429', retryable: true, status: 429, retryAfterMs: 5_000 }),
            );
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });
            const attemptFlags: boolean[] = [];
            let f1 = 0;
            const w1 = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    limiterOptions: { maxWaitMs: 1_000 },
                    fetchJob() {
                        f1 += 1;
                        return f1 <= 1 ? { job: f1, input: 'hi' } : null;
                    },
                    onAttempt(_job, info) {
                        attemptFlags.push(info.willRetry);
                    },
                },
                clock,
            );
            await w1.drain();
            expect(attemptFlags).toEqual([false]);

            // 2. retryAfterMs: 0 uses exponential backoff (retryDelayMs), not 0ms
            const clock2 = createFakeClock(0);
            adapter.reply(
                failure({ code: 'http', status: 408, message: 'retry', retryable: true, retryAfterMs: 0 }),
                answer('ok'),
            );
            const attemptFlags2: boolean[] = [];
            let f2 = 0;
            const w2 = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    limiterOptions: { maxRetries: 1, retryDelayMs: 500, maxWaitMs: 200 },
                    fetchJob() {
                        f2 += 1;
                        return f2 <= 1 ? { job: f2, input: 'hi' } : null;
                    },
                    onAttempt(_job, info) {
                        attemptFlags2.push(info.willRetry);
                    },
                },
                clock2,
            );
            // retryDelayMs (500) > maxWaitMs (200), so willRetry is false despite retryAfterMs: 0
            expect(await w2.drain()).toEqual({
                ok: true,
                data: { done: 0, failed: 1, released: 0, stoppedBy: 'empty' },
            });
            expect(attemptFlags2).toEqual([false]);

            // 3. Sibling halt (concurrency: 2) makes in-flight job 2 report willRetry: false
            const g1 = deferred<void>();
            const g2 = deferred<void>();
            let callN = 0;
            const llm3 = createLlm({
                providers: {
                    p: {
                        adapter: {
                            name: 'p',
                            supports: FULL_SUPPORT,
                            async generate() {
                                callN += 1;
                                if (callN === 1) {
                                    await g1.promise;
                                    return {
                                        ok: false,
                                        error: {
                                            code: 'rate_limited',
                                            message: '429',
                                            retryable: true,
                                            retryAfterMs: 5_000,
                                        },
                                    };
                                }
                                await g2.promise;
                                return {
                                    ok: false,
                                    error: { code: 'http', status: 408, message: '408', retryable: true },
                                };
                            },
                        },
                        models: { chat: 'm' },
                    },
                },
            });
            let f3 = 0;
            const siblingFlags: Record<number, boolean> = {};
            const w3 = createLlmWorker<number, 'chat'>(llm3, {
                model: 'chat',
                concurrency: 2,
                limiterOptions: { maxWaitMs: 1_000, maxRetries: 2 },
                fetchJob() {
                    f3 += 1;
                    return f3 <= 2 ? { job: f3, input: 'hi' } : null;
                },
                onAttempt(job, info) {
                    siblingFlags[job] = info.willRetry;
                },
            });
            const p3 = w3.drain();
            await new Promise((r) => setTimeout(r, 15));
            g1.resolve(); // Job 1 triggers MAX_WAIT_EXCEEDED -> limiter enters 'stopping'
            await new Promise((r) => setTimeout(r, 15));
            g2.resolve(); // Job 2 finishes while stopping -> must report willRetry: false
            await p3;
            expect(siblingFlags).toEqual({ 1: false, 2: false });
        });

        it('supports single { text, title } embed input and handles provider errors and 429 retry', async () => {
            const clock = createFakeClock(0);
            const adapter = createEmbedTestProvider(2);
            adapter.reply(
                (req) => ({
                    ok: true,
                    data: {
                        embeddings: req.input.map((i) => [i.text.length]),
                        model: req.model,
                        usage: { inputTokens: 2 },
                        ms: 1,
                    },
                }),
                () => ({ ok: false, error: { code: 'invalid_request', message: 'bad embed', retryable: false } }),
                () => ({
                    ok: false,
                    error: { code: 'rate_limited', message: '429', retryable: true, retryAfterMs: 1_000 },
                }),
                (req) => ({
                    ok: true,
                    data: {
                        embeddings: req.input.map((i) => [i.text.length]),
                        model: req.model,
                        usage: { inputTokens: 1 },
                        ms: 1,
                    },
                }),
            );
            const llm = createLlm({
                providers: {
                    p: { adapter, models: { vec: { model: 'v', capabilities: { embeddings: true } } } },
                },
            });

            const jobs = [
                { id: 'single-obj', input: { text: 'doc body', title: 'Doc Title' }, task: 'document' as const },
                { id: 'fatal', input: 'fail me' },
                { id: 'retry-429', input: 'recover me' },
            ];
            const done: { id: string; ok: boolean; reason: string; code?: string }[] = [];
            const w = createLlmWorkerWithClock(
                llm,
                {
                    kind: 'embed',
                    model: 'vec',
                    fetchJob() {
                        const next = jobs.shift();
                        return next
                            ? { job: next, input: next.input, ...(next.task ? { task: next.task } : {}) }
                            : null;
                    },
                    onJobDone(job, res, info) {
                        done.push({
                            id: job.id,
                            ok: res.ok,
                            reason: info.reason,
                            ...(res.ok ? {} : { code: res.error.code }),
                        });
                    },
                },
                clock,
            );

            const p = w.drain();
            await clock.advance(1_000);
            expect(await p).toEqual({ ok: true, data: { done: 2, failed: 1, released: 0, stoppedBy: 'empty' } });
            expect(done).toEqual([
                { id: 'single-obj', ok: true, reason: 'completed' },
                { id: 'fatal', ok: false, reason: 'error', code: 'invalid_request' },
                { id: 'retry-429', ok: true, reason: 'completed' },
            ]);
        });

        it('reports failed/error for prepError flushed on stop() and avoids spurious wake() poll', async () => {
            const gate = deferred<void>();
            const adapter: LlmProvider = {
                name: 'p',
                supports: FULL_SUPPORT,
                async generate() {
                    await gate.promise;
                    return {
                        ok: true,
                        data: {
                            text: 'ok',
                            model: 'm',
                            usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                            finishReason: 'stop',
                            ms: 1,
                        },
                    };
                },
            };
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });

            // 1. prepError returned from in-flight fetchJob when stop() runs
            const fetch2Gate = deferred<void>();
            let f = 0;
            const done1: { job: number; status: string; reason: string }[] = [];
            const w1 = createLlmWorker(llm, {
                model: 'chat',
                concurrency: 2,
                async fetchJob() {
                    f += 1;
                    if (f === 1) {
                        return { job: 1, input: 'ok' };
                    }
                    if (f === 2) {
                        await fetch2Gate.promise;
                        return { job: 2, input: '', options: { batch: true } as never }; // prepError
                    }
                    return null;
                },
                onJobDone(job, _res, info) {
                    done1.push({ job, status: info.status, reason: info.reason });
                },
            });
            const p1 = w1.drain();
            await new Promise((r) => setTimeout(r, 15));
            const stopP1 = w1.stop();
            fetch2Gate.resolve();
            gate.resolve();
            const [drainSummary, stopSummary] = await Promise.all([p1, stopP1]);
            expect(drainSummary).toEqual({ ok: true, data: { done: 1, failed: 1, released: 0, stoppedBy: 'stop' } });
            expect(stopSummary).toEqual(drainSummary);
            expect(done1).toEqual([
                { job: 2, status: 'failed', reason: 'error' },
                { job: 1, status: 'done', reason: 'completed' },
            ]);

            // 2. wake() during active daemon run does not trigger an extra fetchJob() after draining
            const llmFast = createLlm({
                providers: { p: { adapter: createFakeProvider('p'), models: { chat: 'm' } } },
            });
            const fetchGate = deferred<void>();
            let fetches = 0;
            const w2 = createLlmWorker(llmFast, {
                model: 'chat',
                async fetchJob() {
                    fetches += 1;
                    if (fetches === 1) {
                        await fetchGate.promise;
                        return { job: 1, input: 'hi' };
                    }
                    return null;
                },
            });
            const d2 = w2.start();
            await new Promise((r) => setTimeout(r, 15));
            w2.wake(); // Called while daemon is running inside limiter
            fetchGate.resolve();
            await w2.whenIdle();
            expect(fetches).toBe(2); // Job 1 + null; no spurious 3rd fetchJob()
            await w2.stop();
            await d2;
        });

        it('reports halted state inside daemon onHalt(), handles FETCH_FAILED in daemon, and shares limits across two workers', async () => {
            const clock = createFakeClock(0);
            const adapter = createFakeProvider('p');
            adapter.reply(
                failure({ code: 'rate_limited', message: '429', retryable: true, status: 429, retryAfterMs: 5_000 }),
            );
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });

            let stateInsideHalt: string | undefined;
            let haltFetched = false;
            const wHalt = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    limiterOptions: { maxWaitMs: 1_000 },
                    fetchJob() {
                        if (haltFetched) {
                            return null;
                        }
                        haltFetched = true;
                        return { job: 1, input: 'hi' };
                    },
                    onHalt() {
                        stateInsideHalt = wHalt.getStatus().state;
                    },
                },
                clock,
            );
            const haltSummary = await wHalt.start();
            expect(haltSummary).toEqual({
                ok: true,
                data: { done: 0, failed: 0, released: 1, stoppedBy: 'max_wait_exceeded' },
            });
            expect(stateInsideHalt).toBe('halted');

            // Daemon FETCH_FAILED
            const wErr = createLlmWorker(llm, {
                model: 'chat',
                fetchJob() {
                    throw new Error('db down');
                },
            });
            expect(await wErr.start()).toMatchObject({ ok: false, error: { code: 'FETCH_FAILED' } });

            // Two concurrent workers sharing sharedLimits.concurrency
            let active = 0;
            let maxActive = 0;
            const sharedGate = deferred<void>();
            const llmShared = createLlm({
                providers: {
                    p: {
                        adapter: {
                            name: 'p',
                            supports: FULL_SUPPORT,
                            async generate() {
                                active += 1;
                                maxActive = Math.max(maxActive, active);
                                await sharedGate.promise;
                                active -= 1;
                                return {
                                    ok: true,
                                    data: {
                                        text: 'ok',
                                        model: 'm',
                                        usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                                        finishReason: 'stop',
                                        ms: 1,
                                    },
                                };
                            },
                        },
                        sharedLimits: { concurrency: 1 },
                        models: { m1: 'm1', m2: 'm2' },
                    },
                },
            });
            let c1 = 0;
            let c2 = 0;
            const wa = createLlmWorker(llmShared, {
                model: 'm1',
                fetchJob: () => (c1++ === 0 ? { job: 1, input: 'a' } : null),
            });
            const wb = createLlmWorker(llmShared, {
                model: 'm2',
                fetchJob: () => (c2++ === 0 ? { job: 2, input: 'b' } : null),
            });
            const pa = wa.drain();
            const pb = wb.drain();
            await new Promise((r) => setTimeout(r, 20));
            expect(active).toBe(1);
            expect(maxActive).toBe(1);
            sharedGate.resolve();
            expect(await Promise.all([pa, pb])).toEqual([
                { ok: true, data: { done: 1, failed: 0, released: 0, stoppedBy: 'empty' } },
                { ok: true, data: { done: 1, failed: 0, released: 0, stoppedBy: 'empty' } },
            ]);
            expect(maxActive).toBe(1);

            // Compile check for union LlmWorkerOptions overload & LlmWorkerCommonOptions export
            const common: LlmWorkerCommonOptions<'m1' | 'm2', number> = { model: 'm1' };
            const unionOpts: LlmWorkerOptions<'m1' | 'm2', number> = { ...common, fetchJob: () => null };
            const wUnion = createLlmWorker(llmShared, unionOpts);
            expect(await wUnion.drain()).toEqual({
                ok: true,
                data: { done: 0, failed: 0, released: 0, stoppedBy: 'empty' },
            });
        });

        it('does not stall fetching when a job enters retry_backoff with default maxBufferSize', async () => {
            const clock = createFakeClock(0);
            const adapter = createFakeProvider('p');
            adapter.reply(
                failure({ code: 'http', status: 408, message: 'retryable', retryable: true }),
                answer('fast-b'),
                answer('retried-a'),
            );
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });

            const fetchedAt: Record<string, number> = {};
            const doneOrder: string[] = [];
            const jobs = ['a', 'b'];
            const worker = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    concurrency: 5,
                    limiterOptions: { maxRetries: 1, retryDelayMs: 60_000 },
                    fetchJob() {
                        const next = jobs.shift();
                        if (next === undefined) {
                            return null;
                        }
                        fetchedAt[next] = clock.now();
                        return { job: next, input: next };
                    },
                    onJobDone(job) {
                        doneOrder.push(job);
                    },
                },
                clock,
            );

            const p = worker.drain();
            await clock.settle(Promise.resolve());
            // Job 'b' was fetched and completed at t=0 while job 'a' sleeps for 60s
            expect(fetchedAt).toEqual({ a: 0, b: 0 });
            expect(doneOrder).toEqual(['b']);

            await clock.advance(60_000);
            expect(await p).toEqual({ ok: true, data: { done: 2, failed: 0, released: 0, stoppedBy: 'empty' } });
            expect(doneOrder).toEqual(['b', 'a']);
        });

        it('caps per-job timeouts at maxRetries + 1 while using global backoff', async () => {
            const clock = createFakeClock(0);
            let calls = 0;
            const adapter: LlmProvider = {
                name: 'p',
                supports: FULL_SUPPORT,
                async generate(req, { signal }) {
                    calls += 1;
                    if (req.messages[0]?.content === 'poison') {
                        await new Promise<void>((resolve) => {
                            signal.addEventListener('abort', () => resolve(), { once: true });
                        });
                        // Mix real-adapter aborted and provider timeout responses across attempts
                        return calls === 1
                            ? { ok: false, error: { code: 'aborted', message: 'Aborted', retryable: false } }
                            : { ok: false, error: { code: 'timeout', message: 'Timed out', retryable: true } };
                    }
                    return {
                        ok: true,
                        data: {
                            text: 'ok',
                            model: 'm',
                            usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                            finishReason: 'stop',
                            ms: 1,
                        },
                    };
                },
            };

            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });
            const backoffs: LlmWorkerBackoffInfo[] = [];
            const attemptWillRetry: boolean[] = [];
            const results: { job: string; status: string; reason: string; code?: string; attempts: number }[] = [];
            const jobs = ['poison', 'healthy'];

            const worker = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    concurrency: 1,
                    timeoutMs: 1_000,
                    limiterOptions: { maxRetries: 2, retryDelayMs: 100, maxWaitMs: Number.POSITIVE_INFINITY },
                    fetchJob() {
                        const next = jobs.shift();
                        return next === undefined ? null : { job: next, input: next };
                    },
                    onAttempt(_job, info) {
                        attemptWillRetry.push(info.willRetry);
                    },
                    onBackoff(info) {
                        backoffs.push(info);
                    },
                    onJobDone(job, res, info) {
                        results.push({
                            job,
                            status: info.status,
                            reason: info.reason,
                            attempts: info.attempts,
                            ...(res.ok ? {} : { code: res.error.code }),
                        });
                    },
                },
                clock,
            );

            const p = worker.drain();
            await clock.advance(1_000); // attempt 1 times out -> backoff_global (min 1000ms)
            await clock.advance(1_000); // backoff expires -> attempt 2 probes
            await clock.advance(1_000); // attempt 2 times out -> backoff_global (min 1000ms)
            await clock.advance(1_000); // backoff expires -> attempt 3 probes
            await clock.advance(1_000); // attempt 3 times out -> fatal (> maxRetries); healthy runs immediately

            expect(await p).toEqual({ ok: true, data: { done: 1, failed: 1, released: 0, stoppedBy: 'empty' } });
            expect(backoffs).toHaveLength(2);
            expect(backoffs.every((b) => b.error.code === 'timeout')).toBe(true);
            expect(attemptWillRetry).toEqual([true, true, false, false]);
            expect(results).toEqual([
                { job: 'poison', status: 'failed', reason: 'error', code: 'timeout', attempts: 3 },
                { job: 'healthy', status: 'done', reason: 'completed', attempts: 1 },
            ]);
        });

        it('limits job losses during a 10-minute provider hang via backoff_global', async () => {
            const clock = createFakeClock(0);
            const adapter: LlmProvider = {
                name: 'p',
                supports: FULL_SUPPORT,
                async generate(_req, { signal }) {
                    if (clock.now() < 600_000) {
                        await new Promise<void>((resolve) => {
                            signal.addEventListener('abort', () => resolve(), { once: true });
                        });
                        return { ok: false, error: { code: 'aborted', message: 'Aborted', retryable: false } };
                    }
                    return {
                        ok: true,
                        data: {
                            text: 'ok',
                            model: 'm',
                            usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                            finishReason: 'stop',
                            ms: 1,
                        },
                    };
                },
            };

            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });
            let nextId = 0;
            const worker = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    concurrency: 5,
                    timeoutMs: 10_000,
                    limiterOptions: {
                        maxRetries: 4,
                        retryDelayMs: 2_000,
                        maxRetryDelayMs: 300_000,
                        maxWaitMs: Number.POSITIVE_INFINITY,
                    },
                    fetchJob() {
                        nextId += 1;
                        return nextId <= 20 ? { job: nextId, input: `job-${nextId}` } : null;
                    },
                },
                clock,
            );

            const p = worker.drain();
            for (let t = 0; t < 700_000; t += 10_000) {
                await clock.advance(10_000);
            }
            const summary = await p;
            expect(summary.ok).toBe(true);
            if (summary.ok) {
                expect(summary.data.failed).toBeLessThanOrEqual(2);
                expect(summary.data.done + summary.data.failed).toBe(20);
                expect(summary.data.released).toBe(0);
            }
        });

        it('caps adapter-reported timeout failures at maxRetries + 1 without timeoutMs', async () => {
            const clock = createFakeClock(0);
            const adapter = createFakeProvider('p');
            adapter.reply(
                failure({ code: 'timeout', message: 'gateway timeout', retryable: true }),
                failure({ code: 'timeout', message: 'gateway timeout', retryable: true }),
                answer('recovered'),
            );
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });
            const jobs = ['poison', 'healthy'];
            const done: { job: string; status: string; code?: string; attempts: number }[] = [];

            const worker = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    concurrency: 1,
                    limiterOptions: { maxRetries: 1, retryDelayMs: 100, maxWaitMs: Number.POSITIVE_INFINITY },
                    fetchJob() {
                        const next = jobs.shift();
                        return next === undefined ? null : { job: next, input: next };
                    },
                    onJobDone(job, res, info) {
                        done.push({
                            job,
                            status: info.status,
                            attempts: info.attempts,
                            ...(res.ok ? {} : { code: res.error.code }),
                        });
                    },
                },
                clock,
            );

            const p = worker.drain();
            await clock.advance(1_000);
            expect(await p).toEqual({ ok: true, data: { done: 1, failed: 1, released: 0, stoppedBy: 'empty' } });
            expect(done).toEqual([
                { job: 'poison', status: 'failed', code: 'timeout', attempts: 2 },
                { job: 'healthy', status: 'done', attempts: 1 },
            ]);
        });

        it('forwards stop({ abort: true }) to in-flight attempts with timeoutMs before the timeout fires', async () => {
            const clock = createFakeClock(0);
            let calls = 0;
            const adapter: LlmProvider = {
                name: 'p',
                supports: FULL_SUPPORT,
                async generate(_req, { signal }) {
                    calls += 1;
                    await new Promise<void>((resolve) => {
                        signal.addEventListener('abort', () => resolve(), { once: true });
                    });
                    return { ok: false, error: { code: 'aborted', message: 'Aborted', retryable: false } };
                },
            };
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });
            const jobs = ['a', 'b', 'c'];
            const done: { job: string; status: string; reason: string; at: number }[] = [];
            const backoffs: LlmWorkerBackoffInfo[] = [];

            const worker = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    concurrency: 2,
                    timeoutMs: 60_000,
                    fetchJob() {
                        const next = jobs.shift();
                        return next === undefined ? null : { job: next, input: next };
                    },
                    onBackoff(info) {
                        backoffs.push(info);
                    },
                    onJobDone(job, _res, info) {
                        done.push({ job, status: info.status, reason: info.reason, at: clock.now() });
                    },
                },
                clock,
            );

            const p = worker.drain();
            await clock.advance(1_000);
            expect(calls).toBe(2);

            const summary = await worker.stop({ abort: true });
            await p;
            expect(summary).toEqual({ ok: true, data: { done: 0, failed: 0, released: 2, stoppedBy: 'stop' } });
            expect(done).toEqual([
                { job: 'a', status: 'released', reason: 'aborted', at: 1_000 },
                { job: 'b', status: 'released', reason: 'aborted', at: 1_000 },
            ]);

            // Cleared per-attempt timers: nothing fires at the former 60s timeout
            await clock.advance(120_000);
            expect(calls).toBe(2);
            expect(done).toHaveLength(2);
            expect(backoffs).toEqual([]);
        });

        it('preserves unexpected error code when adapter.mergeExtra throws on push path', async () => {
            const adapter: LlmProvider = {
                name: 'p',
                supports: FULL_SUPPORT,
                mergeExtra() {
                    throw new Error('merge boom');
                },
                async generate() {
                    return {
                        ok: true,
                        data: {
                            text: 'ok',
                            model: 'm',
                            usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                            finishReason: 'stop',
                            ms: 1,
                        },
                    };
                },
            };
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });
            const res = await llm.chat('hi');
            expect(res.ok).toBe(false);
            if (!res.ok) {
                expect(res.error.code).toBe('unexpected');
                expect(res.error.message).toBe('merge boom');
            }
        });

        it('allows restarting daemon and drain directly inside onHalt()', async () => {
            const adapter = createFakeProvider('p');
            adapter.reply(answer('recovered-daemon'));
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });

            // 1. Daemon restart from onHalt on FETCH_FAILED
            let daemonFetchCount = 0;
            let restartPromise: Promise<Result<LlmWorkerSummary, LimiterError>> | undefined;
            const daemonDone: string[] = [];
            const daemon = createLlmWorker(llm, {
                model: 'chat',
                fetchJob() {
                    daemonFetchCount += 1;
                    if (daemonFetchCount === 1) {
                        throw new Error('transient db glitch');
                    }
                    if (daemonFetchCount === 2) {
                        return { job: 'j1', input: 'hi' };
                    }
                    return null;
                },
                onJobDone(job) {
                    daemonDone.push(job);
                    void daemon.stop();
                },
                onHalt() {
                    expect(daemon.getStatus().state).toBe('halted');
                    expect(daemon.getStatus().mode).toBe('idle');
                    restartPromise = daemon.start();
                },
            });

            const firstRes = await daemon.start();
            expect(firstRes).toMatchObject({ ok: false, error: { code: 'FETCH_FAILED' } });
            expect(await restartPromise).toEqual({
                ok: true,
                data: { done: 1, failed: 0, released: 0, stoppedBy: 'stop' },
            });
            expect(daemonDone).toEqual(['j1']);

            // 2. Drain restart from onHalt on max_wait_exceeded
            const clock = createFakeClock(0);
            adapter.reply(
                failure({ code: 'rate_limited', message: '429', retryable: true, status: 429, retryAfterMs: 5_000 }),
                answer('drain-ok'),
            );
            let drainFetch = 0;
            let drainRestart: Promise<Result<LlmWorkerSummary, LimiterError>> | undefined;
            const drainWorker = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    concurrency: 1,
                    limiterOptions: { maxWaitMs: 1_000 },
                    fetchJob() {
                        drainFetch += 1;
                        return drainFetch <= 2 ? { job: drainFetch, input: 'hi' } : null;
                    },
                    onHalt() {
                        drainRestart = drainWorker.drain({ force: true });
                    },
                },
                clock,
            );
            const haltDrain = await drainWorker.drain();
            expect(haltDrain).toEqual({
                ok: true,
                data: { done: 0, failed: 0, released: 1, stoppedBy: 'max_wait_exceeded' },
            });
            expect(await drainRestart).toEqual({
                ok: true,
                data: { done: 1, failed: 0, released: 0, stoppedBy: 'empty' },
            });
        });

        it('does not fire spurious onBackoff after restart when prior lock has expired', async () => {
            const clock = createFakeClock(1_000);
            const adapter = createFakeProvider('p');
            adapter.reply(
                failure({ code: 'rate_limited', message: '429', retryable: true, status: 429, retryAfterMs: 4_000 }),
                failure({ code: 'http', status: 400, message: 'bad request', retryable: false }),
            );
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });
            const backoffs: LlmWorkerBackoffInfo[] = [];
            let fetches = 0;

            const worker = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    limiterOptions: { maxWaitMs: 1_000 },
                    fetchJob() {
                        fetches += 1;
                        return fetches === 1 || fetches === 3 ? { job: fetches, input: 'hi' } : null;
                    },
                    onBackoff(info) {
                        backoffs.push(info);
                    },
                },
                clock,
            );

            // Run 1 halts on 429, leaving lockUntil = 5_000
            await worker.drain();
            expect(backoffs).toHaveLength(0);

            // Advance past expired lock (now = 10_000 > lockUntil = 5_000) and fail probe with HTTP 400
            await clock.advance(9_000);
            const run2 = await worker.drain();
            expect(run2).toEqual({ ok: true, data: { done: 0, failed: 1, released: 0, stoppedBy: 'empty' } });
            expect(backoffs).toHaveLength(0);
        });

        it('preserves createLlm limiterOptions when worker override has explicit undefined', async () => {
            const clock = createFakeClock(0);
            const adapter = createFakeProvider('p');
            adapter.reply(
                failure({ code: 'rate_limited', message: '429', retryable: true, status: 429, retryAfterMs: 2_000 }),
            );
            const llm = createLlm({
                limiterOptions: { maxWaitMs: 500 },
                providers: { p: { adapter, models: { chat: 'm' } } },
            });
            let fetched = false;
            const worker = createLlmWorkerWithClock(
                llm,
                {
                    model: 'chat',
                    limiterOptions: { maxWaitMs: undefined, maxRetries: 1 } as never,
                    fetchJob() {
                        if (fetched) {
                            return null;
                        }
                        fetched = true;
                        return { job: 1, input: 'hi' };
                    },
                },
                clock,
            );
            // maxWaitMs: 500 from createLlm is preserved, so 2000ms lock immediately halts with max_wait_exceeded
            expect(await worker.drain()).toEqual({
                ok: true,
                data: { done: 0, failed: 0, released: 1, stoppedBy: 'max_wait_exceeded' },
            });
        });

        it('preserves cumulative totals in getStatus() when daemon halts with FETCH_FAILED', async () => {
            const adapter = createFakeProvider('p');
            adapter.reply(answer('one'), answer('two'));
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });

            let step = 0;
            const worker = createLlmWorker(llm, {
                model: 'chat',
                fetchJob() {
                    step += 1;
                    if (step === 1) {
                        return { job: 1, input: 'one' };
                    }
                    if (step === 2) {
                        return null;
                    }
                    if (step === 3) {
                        return { job: 2, input: 'two' };
                    }
                    throw new Error('db lost');
                },
            });

            const p = worker.start();
            await worker.whenIdle();
            expect(worker.getStatus().totals).toEqual({ done: 1, failed: 0, released: 0 });
            worker.wake();
            expect(await p).toMatchObject({ ok: false, error: { code: 'FETCH_FAILED' } });
            expect(worker.getStatus().totals).toEqual({ done: 2, failed: 0, released: 0 });
        });

        it('stops daemon cleanly while a job is in flight', async () => {
            const gate = deferred<void>();
            const adapter: LlmProvider = {
                name: 'p',
                supports: FULL_SUPPORT,
                async generate() {
                    await gate.promise;
                    return {
                        ok: true,
                        data: {
                            text: 'ok',
                            model: 'm',
                            usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                            finishReason: 'stop',
                            ms: 1,
                        },
                    };
                },
            };
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });
            let f1 = 0;
            const dWorker = createLlmWorker(llm, {
                model: 'chat',
                fetchJob: () => (f1++ === 0 ? { job: 1, input: 'hi' } : null),
            });
            const dp = dWorker.start();
            await new Promise((r) => setTimeout(r, 10));
            const stopP = dWorker.stop();
            gate.resolve();
            expect(await stopP).toEqual({ ok: true, data: { done: 1, failed: 0, released: 0, stoppedBy: 'stop' } });
            await dp;
        });

        it('returns empty stop summary when stop() is called while idle', async () => {
            const adapter = createFakeProvider('p');
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });
            const worker = createLlmWorker(llm, { model: 'chat', fetchJob: () => null });
            expect(await worker.stop()).toEqual({
                ok: true,
                data: { done: 0, failed: 0, released: 0, stoppedBy: 'stop' },
            });
        });

        it('re-polls fetchJob when wake() is called during drain()', async () => {
            const gate = deferred<void>();
            const llm = createLlm({
                providers: {
                    p: {
                        adapter: {
                            name: 'p',
                            supports: FULL_SUPPORT,
                            async generate() {
                                await gate.promise;
                                return {
                                    ok: true,
                                    data: {
                                        text: 'ok',
                                        model: 'm',
                                        usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                                        finishReason: 'stop',
                                        ms: 1,
                                    },
                                };
                            },
                        },
                        models: { chat: 'm' },
                    },
                },
            });
            let f = 0;
            const drainW = createLlmWorker(llm, {
                model: 'chat',
                fetchJob() {
                    f += 1;
                    return f === 1 || f === 3 ? { job: f, input: 'hi' } : null;
                },
            });
            const drainP = drainW.drain();
            await new Promise((r) => setTimeout(r, 10));
            drainW.wake();
            gate.resolve();
            expect(await drainP).toEqual({ ok: true, data: { done: 2, failed: 0, released: 0, stoppedBy: 'empty' } });
        });

        it('swallows exceptions thrown by onError without crashing the worker', async () => {
            const adapter = createFakeProvider('p');
            adapter.reply(answer('ok'));
            const llm = createLlm({ providers: { p: { adapter, models: { chat: 'm' } } } });
            let f = 0;
            const worker = createLlmWorker(llm, {
                model: 'chat',
                fetchJob: () => (f++ === 0 ? { job: 1, input: 'hi' } : null),
                onJobDone() {
                    throw new Error('jobDone boom');
                },
                onError() {
                    throw new Error('onError boom');
                },
            });
            expect(await worker.drain()).toEqual({
                ok: true,
                data: { done: 1, failed: 0, released: 0, stoppedBy: 'empty' },
            });
        });

        it('rejects invalid embed job fields as invalid_request', async () => {
            const embedAdapter = createEmbedTestProvider(2);
            const llmEmbed = createLlm({
                providers: {
                    p: { adapter: embedAdapter, models: { vec: { model: 'v', capabilities: { embeddings: true } } } },
                },
            });
            const badEmbedJobs = [
                { job: 'empty', input: [] },
                { job: 'bad-task', input: 'x', task: 'invalid' as never },
                { job: 'bad-title', input: { text: 'x', title: 't' } },
                { job: 'bad-dims', input: 'x', dimensions: 0 },
            ];
            const embedErrors: string[] = [];
            const embedW = createLlmWorker(llmEmbed, {
                kind: 'embed',
                model: 'vec',
                fetchJob() {
                    const next = badEmbedJobs.shift();
                    return next === undefined ? null : (next as never);
                },
                onJobDone(_job, res) {
                    if (!res.ok) {
                        embedErrors.push(res.error.code);
                    }
                },
            });
            expect(await embedW.drain()).toEqual({
                ok: true,
                data: { done: 0, failed: 4, released: 0, stoppedBy: 'empty' },
            });
            expect(embedErrors).toEqual(['invalid_request', 'invalid_request', 'invalid_request', 'invalid_request']);
        });

        it('falls back to Date.now() when injected clock.now() returns NaN or throws', async () => {
            let readNowCalls = 0;
            const flakyClock = {
                now() {
                    if (new Error().stack?.includes('readNow')) {
                        readNowCalls += 1;
                        if (readNowCalls === 1) {
                            return Number.NaN;
                        }
                        if (readNowCalls === 2) {
                            throw new Error('clock fail');
                        }
                    }
                    return Date.now();
                },
                setTimeout: globalThis.setTimeout.bind(globalThis),
                clearTimeout: globalThis.clearTimeout.bind(globalThis),
            };
            const fastAdapter = createFakeProvider('p');
            fastAdapter.reply(answer('ok'));
            const llmClock = createLlm({ providers: { p: { adapter: fastAdapter, models: { chat: 'm' } } } });
            let fc = 0;
            const cw = createLlmWorkerWithClock(
                llmClock,
                {
                    model: 'chat',
                    fetchJob: () => (fc++ === 0 ? { job: 1, input: 'hi' } : null),
                },
                flakyClock,
            );
            expect(await cw.drain()).toEqual({
                ok: true,
                data: { done: 1, failed: 0, released: 0, stoppedBy: 'empty' },
            });
        });

        it('enforces independent generate and embed concurrency buckets in push mode without a worker', async () => {
            let genActive = 0;
            let genMax = 0;
            let embedActive = 0;
            let embedMax = 0;
            const genGate = deferred<void>();
            const embedGate = deferred<void>();

            const adapter: LlmProvider = {
                name: 'p',
                supports: { ...FULL_SUPPORT, embeddings: true },
                async generate() {
                    genActive += 1;
                    genMax = Math.max(genMax, genActive);
                    await genGate.promise;
                    genActive -= 1;
                    return {
                        ok: true,
                        data: {
                            text: 'ok',
                            model: 'm',
                            usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                            finishReason: 'stop',
                            ms: 1,
                        },
                    };
                },
                async embed(req) {
                    embedActive += 1;
                    embedMax = Math.max(embedMax, embedActive);
                    await embedGate.promise;
                    embedActive -= 1;
                    return {
                        ok: true,
                        data: {
                            embeddings: req.input.map(() => [1]),
                            model: req.model,
                            usage: { inputTokens: 1 },
                            ms: 1,
                        },
                    };
                },
            };

            const llm = createLlm({
                providers: {
                    p: {
                        adapter,
                        models: {
                            m: { model: 'm', modelLimits: { concurrency: 1 }, capabilities: { embeddings: true } },
                        },
                    },
                },
            });

            const gp1 = llm.m('a');
            const gp2 = llm.m('b');
            const ep1 = llm.embed({ model: 'm', input: 'x' });
            const ep2 = llm.embed({ model: 'm', input: 'y' });
            await new Promise((r) => setTimeout(r, 20));
            expect(genMax).toBe(1);
            expect(embedMax).toBe(1);
            genGate.resolve();
            embedGate.resolve();
            const results = await Promise.all([gp1, gp2, ep1, ep2]);
            expect(results.every((r) => r.ok)).toBe(true);
        });
    });
});
