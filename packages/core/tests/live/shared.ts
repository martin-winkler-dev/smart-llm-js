// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

// Shared helpers and fixtures for provider live suites (`packages/<provider>/tests/live/*.live.ts`); sends no requests.
// Suites run only via `bun run test:live <provider...>` (`packages/core/tests/live/run.ts`), which sets `LIVE_PROVIDERS`.
// Logs one line per request; API keys and the Google Cloud project ID are masked in logs and thrown errors.

import { expect } from 'bun:test';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
    createLlmWorker,
    imageFromFile,
    type Llm,
    type LlmEmbedOutput,
    type LlmEmbedWorkerJob,
    type LlmError,
    type LlmErrorCode,
    type LlmGenerateWorkerJob,
    type LlmJsonSchema,
    type LlmLimiterOptions,
    type LlmMessage,
    type LlmOutput,
    type LlmTool,
    type LlmWorkerCallOptions,
    type LlmWorkerJobInfo,
    type Result,
} from '@smart-llm/core';

// -------------------------------------------------------------------
// --- 1. Types
// -------------------------------------------------------------------

/** Result and `onJobDone` info for one worker job. */
type JobOutcome<T> = { result: Result<T, LlmError>; info: LlmWorkerJobInfo };

/** Expected provider finish reasons for `expectGenerateWorker`. */
export type WorkerFinish = { stop: string; truncated: string };

// -------------------------------------------------------------------
// --- 2. Constants
// -------------------------------------------------------------------

/** Providers selected by `packages/core/tests/live/run.ts` (env `LIVE_PROVIDERS`, comma-separated). */
const SELECTED: ReadonlySet<string> = new Set((process.env.LIVE_PROVIDERS ?? '').split(',').filter(Boolean));

/**
 * **Limiter options for live suites**: one attempt per call, no retries.
 *
 * - `maxRetries: 0`: disables retries for 408/409/425
 * - `maxWaitMs: 500`: below 1 s minimum backoff, so 429/5xx/timeout/network fail fast (`MAX_WAIT_EXCEEDED`)
 */
export const LIVE_LIMITER: LlmLimiterOptions = { maxRetries: 0, maxWaitMs: 500 };

/** Single HTTP request timeout. */
export const REQUEST_TIMEOUT_MS = 120_000;

/** Secret env values masked in logs and errors. */
const SECRETS = ['ANTHROPIC_API_KEY', 'DEEPSEEK_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_CLOUD_PROJECT']
    .map((key) => process.env[key])
    .filter((value): value is string => value !== undefined && value !== '');

/** Whitespace runs collapsed to single spaces in logs. */
const MATCH_WHITESPACE = /\s+/g;

/** Image with the single word PELICAN. */
export const PELICAN_PATH = fileURLToPath(new URL('../fixtures/word-pelican.png', import.meta.url));

/** Schema for `classifyMessages`: word class of "blorf" (noun) and image word (PELICAN). */
export const CLASSIFY_SCHEMA: LlmJsonSchema = {
    type: 'object',
    properties: {
        kind: { type: 'string', enum: ['noun', 'verb', 'adjective'] },
        word: { type: 'string' },
    },
    required: ['kind', 'word'],
};

/** Prompt with two computed answers: `a` is 31, `b` is 19. */
export const REASONING_PROMPT =
    'Return a JSON object with the integers "a" and "b": a = (4817 * 293) mod 97, b = the digit sum of 4817 * 293.';

/** Function tools: `get_weather` strict, `get_time` not. */
export const TOOLS: LlmTool[] = [
    {
        type: 'function',
        function: {
            name: 'get_weather',
            description: 'Current weather of a city.',
            parameters: {
                type: 'object',
                properties: { city: { type: 'string' } },
                required: ['city'],
                additionalProperties: false,
            },
            strict: true,
        },
    },
    {
        type: 'function',
        function: {
            name: 'get_time',
            description: 'Current local time in an IANA time zone.',
            parameters: { type: 'object', properties: { zone: { type: 'string' } }, required: ['zone'] },
        },
    },
];

/** Tool round-trip prompt: (4817 * 293) mod 97 = 31 (odd), selecting Rome. */
export const WEATHER_MESSAGES: LlmMessage[] = [
    {
        role: 'user',
        content:
            'Compute (4817 * 293) mod 97. If the result is odd, get the current weather for Rome; if it is even, for Oslo. Use the tool.',
    },
];

/** Result returned for every `get_weather` call. */
export const WEATHER_RESULT = { city: 'Rome', celsius: 17, sky: 'light rain' };

/** Embedding documents; `QUERY` matches index 2 (second chunk when chunked by 2). */
export const DOCUMENTS = [
    { text: 'The bakery opens at six and sells rye bread and croissants.', title: 'Shop' },
    { text: 'The striker scored twice in the second half of the final.', title: 'Sports' },
    { text: 'Mitochondria produce ATP through oxidative phosphorylation.', title: 'Cell biology' },
];

/** Embedding query matching `DOCUMENTS[2]`. */
export const QUERY = 'Which organelle makes the energy carrier of the cell?';

// -------------------------------------------------------------------
// --- 3. Exported Functions
// -------------------------------------------------------------------

/**
 * **Checks whether a provider suite should run**: logs skip reason when returning `false`.
 *
 * - skips when `provider` is absent from `LIVE_PROVIDERS`
 * - skips when any `envKeys` var is unset/empty or any `files` path is missing
 */
export function isLive(provider: string, envKeys: readonly string[] = [], files: readonly string[] = []): boolean {
    if (!SELECTED.has(provider)) {
        console.warn(`[live] ${provider}: skipped, not selected (bun run test:live ${provider})`);
        return false;
    }
    const missing = [
        ...envKeys.filter((key) => !process.env[key]).map((key) => `env ${key}`),
        ...files.filter((file) => !existsSync(file)).map((file) => `file ${file}`),
    ];
    if (missing.length > 0) {
        console.warn(`[live] ${provider}: skipped, missing ${missing.join(', ')}`);
        return false;
    }
    return true;
}

/** Masks secret values and collapses whitespace. */
export function mask(text: string): string {
    let masked = text;
    for (const secret of SECRETS) {
        masked = masked.replaceAll(secret, '<masked>');
    }
    return masked.replace(MATCH_WHITESPACE, ' ');
}

/** Logs one masked line. */
export function log(label: string, text: string): void {
    console.log(mask(`[live] ${label}: ${text}`));
}

/** Compact error summary for logs. */
export function describeError(error: LlmError): string {
    const output = error.output === undefined ? '' : ` finish=${error.output.finishReason}`;
    const cause = error.cause === undefined ? '' : ` cause=${error.cause.code}`;
    return `${error.code} status=${error.status ?? '-'} retryable=${error.retryable} ${error.message.slice(0, 240)}${output}${cause}`;
}

/** Compact generate-output summary for logs. */
export function describeOutput(data: LlmOutput): string {
    const usage = `${data.usage.inputTokens}/${data.usage.outputTokens}/${data.usage.reasoningTokens ?? 0}`;
    return [
        `text=${JSON.stringify(data.text.slice(0, 80))}`,
        data.json === undefined ? '' : `json=${JSON.stringify(data.json).slice(0, 120)}`,
        data.toolCalls === undefined ? '' : `tools=${data.toolCalls.map((call) => call.function.name).join(',')}`,
        data.reasoning === undefined ? '' : `reasoning=${data.reasoning.length}ch`,
        data.sources === undefined ? '' : `sources=${data.sources.length}`,
        `finish=${data.finishReason} usage=${usage} attempts=${data.attempts}`,
    ]
        .filter((part) => part !== '')
        .join(' ');
}

/** Compact embedding-output summary for logs. */
export function describeEmbedding(data: LlmEmbedOutput): string {
    return `${data.embeddings.length} x ${data.embeddings[0]?.length ?? 0} calls=${data.calls} attempts=${data.attempts}`;
}

/** Runs one call and logs label, elapsed ms, and compact result. */
export async function send<T>(
    label: string,
    call: () => Promise<Result<T, LlmError>>,
    describeData: (data: T) => string,
): Promise<Result<T, LlmError>> {
    const startedAt = performance.now();
    const result = await call();
    const ms = Math.round(performance.now() - startedAt);
    log(label, `${ms} ms ${result.ok ? `ok ${describeData(result.data)}` : `FAIL ${describeError(result.error)}`}`);
    return result;
}

/**
 * Unwraps a successful result.
 * @throws {Error} Masked error summary when `result` failed.
 */
export function expectOk<T>(label: string, result: Result<T, LlmError>): T {
    if (!result.ok) {
        throw new Error(mask(`${label}: expected ok, got ${describeError(result.error)}`));
    }
    return result.data;
}

/**
 * Asserts a failed result with matching error code (and optional status).
 * @throws {Error} Masked mismatch summary when `result` succeeded or differs.
 */
export function expectError<T>(
    label: string,
    result: Result<T, LlmError>,
    code: LlmErrorCode,
    status?: number,
): LlmError {
    if (result.ok) {
        throw new Error(`${label}: expected ${code}, got ok`);
    }
    const { error } = result;
    if (error.code !== code || (status !== undefined && error.status !== status)) {
        throw new Error(mask(`${label}: expected ${code} ${status ?? ''}, got ${describeError(error)}`));
    }
    return error;
}

/**
 * **Verifies immediate halt on 1 ms timeout**: single attempt ending in a `limiter` error.
 *
 * - sends at most one request, typically aborted before API responds
 * - asserts `MAX_WAIT_EXCEEDED`, `retryable: false`, `attempts: 1`, and retryable `timeout` cause
 */
export async function expectTimeoutHalt<T>(label: string, call: () => Promise<Result<T, LlmError>>): Promise<void> {
    const error = expectError(label, await send(label, call, () => 'unexpected ok'), 'limiter');
    expect(error).toMatchObject({ limiterCode: 'MAX_WAIT_EXCEEDED', retryable: false, attempts: 1 });
    expect(error.cause).toMatchObject({ code: 'timeout', retryable: true });
}

/**
 * Builds system, developer, and user messages (with PELICAN image) for `CLASSIFY_SCHEMA`.
 * @throws {Error} When `PELICAN_PATH` fixture is missing.
 */
export async function classifyMessages(): Promise<LlmMessage[]> {
    if (!existsSync(PELICAN_PATH)) {
        throw new Error(`image fixture missing at ${PELICAN_PATH}`);
    }
    return [
        { role: 'system', content: 'You classify invented English words by their role in a sentence and read images.' },
        { role: 'developer', content: 'Answer only with the JSON object.' },
        {
            role: 'user',
            content: [
                {
                    type: 'text',
                    text: 'Sentence: "The children found a shiny blorf under the bridge." Give the word class of "blorf" as kind and the single word shown in the image as word.',
                },
                await imageFromFile(PELICAN_PATH),
            ],
        },
    ];
}

/**
 * **Verifies generate worker across two sequential jobs**: one completed, one failed (`concurrency: 1`).
 *
 * - `stop` job: counts 1–10 with `stop: ['6']`, `temperature: 0`, `seed: 7`; expects `5` without `6`
 * - `truncated` job: `max_tokens: 20` on a long answer; expects `truncated` error, job `failed` with reason `error`
 * - `options`: merged into both jobs (e.g. `reasoning_effort`)
 */
export async function expectGenerateWorker(
    llm: Llm<never>,
    model: string,
    finish: WorkerFinish,
    options: LlmWorkerCallOptions = {},
): Promise<void> {
    const jobs: LlmGenerateWorkerJob<string>[] = [
        {
            job: 'stop',
            input: 'Count from 1 to 10 in digits, comma separated, nothing else.',
            options: { ...options, stop: ['6'], temperature: 0, seed: 7, max_tokens: 1000 },
        },
        { job: 'truncated', input: 'Write 300 words about bibliographies.', options: { ...options, max_tokens: 20 } },
    ];
    const outcomes = new Map<string, JobOutcome<LlmOutput>>();
    const worker = createLlmWorker(llm, {
        model,
        concurrency: 1,
        fetchJob: () => jobs.shift() ?? null,
        onJobDone: (job, result, info) => {
            const text = result.ok ? `ok ${describeOutput(result.data)}` : `FAIL ${describeError(result.error)}`;
            log(`worker ${job}`, `${info.status} ${info.reason} ${text}`);
            outcomes.set(job, { result, info });
        },
    });
    const summary = await worker.drain();
    expect(summary).toEqual({ ok: true, data: { done: 1, failed: 1, released: 0, stoppedBy: 'empty' } });
    const stop = outcomes.get('stop');
    expect(stop?.info).toMatchObject({ status: 'done', reason: 'completed', attempts: 1 });
    const stopData = expectOk('worker stop', stop?.result ?? missing('worker stop'));
    expect(stopData.text).toContain('5');
    expect(stopData.text).not.toContain('6');
    expect(stopData.finishReason).toBe(finish.stop);
    expect(stopData.settings).toMatchObject({ stop: ['6'], max_tokens: 1000 });
    const truncated = outcomes.get('truncated');
    expect(truncated?.info).toMatchObject({ status: 'failed', reason: 'error', attempts: 1 });
    const error = expectError('worker truncated', truncated?.result ?? missing('worker truncated'), 'truncated');
    expect(error.output?.finishReason).toBe(finish.truncated);
    expect(error.retryable).toBe(false);
}

/** Drains one embed worker job, asserting `done: 1` and `completed` info, and returns embeddings. */
export async function embedWithWorker(
    llm: Llm<never>,
    model: string,
    job: Omit<LlmEmbedWorkerJob<string>, 'job'>,
): Promise<LlmEmbedOutput> {
    const jobs: LlmEmbedWorkerJob<string>[] = [{ job: 'query', ...job }];
    let outcome: JobOutcome<LlmEmbedOutput> | undefined;
    const worker = createLlmWorker(llm, {
        kind: 'embed',
        model,
        concurrency: 1,
        fetchJob: () => jobs.shift() ?? null,
        onJobDone: (_job, result, info) => {
            const text = result.ok ? `ok ${describeEmbedding(result.data)}` : `FAIL ${describeError(result.error)}`;
            log('embed worker', `${info.status} ${info.reason} ${text}`);
            outcome = { result, info };
        },
    });
    const summary = await worker.drain();
    expect(summary).toEqual({ ok: true, data: { done: 1, failed: 0, released: 0, stoppedBy: 'empty' } });
    expect(outcome?.info).toMatchObject({ status: 'done', reason: 'completed', attempts: 1 });
    return expectOk('embed worker', outcome?.result ?? missing('embed worker'));
}

/** Returns index of vector closest to `query` by cosine similarity and logs scores. */
export function closestIndex(label: string, query: number[], vectors: number[][]): number {
    const scores = vectors.map((vector) => cosine(query, vector));
    log(label, `scores ${scores.map((score) => score.toFixed(3)).join(' ')}`);
    return scores.indexOf(Math.max(...scores));
}

/** Cosine similarity of two equal-length vectors. */
export function cosine(a: number[], b: number[]): number {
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

// -------------------------------------------------------------------
// --- 4. Private Functions
// -------------------------------------------------------------------

/**
 * Throws for a missing expected value (e.g. worker job outcome).
 * @throws {Error} Always.
 */
function missing(what: string): never {
    throw new Error(`${what}: missing`);
}
