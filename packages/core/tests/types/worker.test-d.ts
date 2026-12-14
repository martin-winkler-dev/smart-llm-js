// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

import {
    createLlm,
    createLlmWorker,
    type LimiterError,
    type LimiterErrorCode,
    type LlmEmbedOutput,
    type LlmError,
    type LlmOutput,
    type LlmWorkerCommonOptions,
    type LlmWorkerOptions,
    type Result,
} from '../../src/index.js';

// -------------------------------------------------------------------
// --- 1. Types
// -------------------------------------------------------------------

/** Sample job row for type tests. */
type Row = { id: number; prompt: string };

// -------------------------------------------------------------------
// --- 2. Constants
// -------------------------------------------------------------------

/** Minimal provider stub supporting generate and embed. */
const dummyAdapter = {
    name: 'p',
    supports: { embeddings: true as const },
    async generate() {
        return {
            ok: true as const,
            data: {
                text: 'ok',
                model: 'm',
                usage: { inputTokens: 1, outputTokens: 1, reasoningTokens: 0 },
                finishReason: 'stop' as const,
                ms: 1,
            },
        };
    },
    async embed() {
        return {
            ok: true as const,
            data: { embeddings: [[1]], model: 'e', usage: { inputTokens: 1 }, ms: 1 },
        };
    },
};

const llm = createLlm({
    providers: {
        p: {
            adapter: dummyAdapter,
            models: {
                flash: 'm',
                vec: { model: 'e', capabilities: { embeddings: true } },
            },
        },
    },
});

// Zero type arguments: infers M and J, autocompletes model, rejects unknown model
const inferredWorker = createLlmWorker(llm, {
    model: 'flash',
    fetchJob: () => ({ job: { id: 1, prompt: 'hi' }, input: 'hi' }),
    onJobDone(job, result) {
        const _id: number = job.id;
        const _res: Result<LlmOutput, LlmError> = result;
        void _id;
        void _res;
    },
});
void inferredWorker;

createLlmWorker(llm, {
    // @ts-expect-error invalid model name must be rejected
    model: 'missing',
    fetchJob: () => null,
});

// Single type argument <Row>: types job as Row in callbacks
const explicitJobWorker = createLlmWorker<Row>(llm, {
    model: 'flash',
    fetchJob: () => null,
    onAttempt(job) {
        const _prompt: string = job.prompt;
        void _prompt;
    },
    onJobDone(job, result) {
        const _id: number = job.id;
        const _res: Result<LlmOutput, LlmError> = result;
        void _id;
        void _res;
    },
    onError(_err, ctx) {
        const _id: number | undefined = ctx.job?.id;
        void _id;
    },
});
void explicitJobWorker;

// Two type arguments <Row, 'flash' | 'vec'>: accepts known model, rejects unknown
const twoArgWorker = createLlmWorker<Row, 'flash' | 'vec'>(llm, {
    model: 'vec',
    kind: 'embed',
    fetchJob: () => null,
    onJobDone(job, result) {
        const _id: number = job.id;
        const _res: Result<LlmEmbedOutput, LlmError> = result;
        void _id;
        void _res;
    },
});
void twoArgWorker;

createLlmWorker<Row, 'flash' | 'vec'>(llm, {
    // @ts-expect-error invalid model name with two explicit type arguments
    model: 'other',
    fetchJob: () => null,
});

// Union LlmWorkerOptions overload and LlmWorkerCommonOptions export
const common: LlmWorkerCommonOptions<'flash' | 'vec', Row> = { model: 'flash' };
const unionOpts: LlmWorkerOptions<'flash' | 'vec', Row> = { ...common, fetchJob: () => null };
const unionWorker = createLlmWorker(llm, unionOpts);
void unionWorker;

// Rejects internal clock option
createLlmWorker(llm, {
    model: 'flash',
    fetchJob: () => null,
    // @ts-expect-error clock is internal-only
    clock: { now: () => 0, setTimeout: () => 0, clearTimeout: () => {} },
});

// LimiterError, LimiterErrorCode, and getStatus().totals types
const _code: LimiterErrorCode = 'FETCH_FAILED';
const _err: LimiterError | undefined = undefined;
const _totals: { done: number; failed: number; released: number } = inferredWorker.getStatus().totals;
void _code;
void _err;
void _totals;
