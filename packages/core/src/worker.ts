// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

import {
    type Bucket,
    type Clock,
    createLimiter,
    createLimiterError,
    type JobOutcome,
    type JobResult,
    type LimiterError,
    type LimiterOptions,
} from 'smart-limit';
import { validateLimiterOptions } from './limits.js';
import {
    type Answer,
    type AttemptError,
    attempt,
    attemptEmbed,
    type EmbedJob,
    errorMessage,
    estimateEmbedTokens,
    fromLimiterError,
    getLlmInternals,
    type Job,
    type ModelEntry,
    namesOf,
    prepareModelJob,
    type SharedSettings,
    toCallError,
    toModelCall,
    validateEmbedRequestFields,
    validateExtra,
} from './llm.js';
import { checkKeys, copyPlain, isPlainObject, validateDefaults } from './request.js';
import type {
    Llm,
    LlmDefaults,
    LlmEmbedOutput,
    LlmEmbedWorkerOptions,
    LlmError,
    LlmGenerateWorkerOptions,
    LlmLimiterOptions,
    LlmOutput,
    LlmProviderEmbedOutput,
    LlmSettings,
    LlmWorker,
    LlmWorkerAttemptInfo,
    LlmWorkerBackoffInfo,
    LlmWorkerDoneReason,
    LlmWorkerErrorContext,
    LlmWorkerErrorSource,
    LlmWorkerJobInfo,
    LlmWorkerKind,
    LlmWorkerMode,
    LlmWorkerOptions,
    LlmWorkerState,
    LlmWorkerStatus,
    LlmWorkerStopReason,
    LlmWorkerSummary,
    Result,
} from './types.js';

// -------------------------------------------------------------------
// --- 1. Types
// -------------------------------------------------------------------

/** Internal generate job wrapper tracked across fetch, attempts, and completion. */
type GenerateWorkerJob<J> = {
    kind: 'generate';
    userJob: J;
    fetchedAt: number;
    firstAttemptAt?: number;
    totalAttemptMs: number;
    attempts: number;
    timeouts: number;
    abortedByStop: boolean;
    prepError?: LlmError;
    inner?: Job;
    settings?: LlmSettings;
};

/** Internal embed job wrapper tracked across fetch, attempts, and completion. */
type EmbedWorkerJob<J> = {
    kind: 'embed';
    userJob: J;
    fetchedAt: number;
    firstAttemptAt?: number;
    totalAttemptMs: number;
    attempts: number;
    timeouts: number;
    abortedByStop: boolean;
    prepError?: LlmError;
    inner?: EmbedJob;
};

type WorkerJob<J> = GenerateWorkerJob<J> | EmbedWorkerJob<J>;

// -------------------------------------------------------------------
// --- 2. Constants
// -------------------------------------------------------------------

/** Fallback concurrency when neither worker nor model/provider sets a limit. */
const DEFAULT_WORKER_CONCURRENCY = 5;

/** Fallback retry count matching smart-limit default. */
const DEFAULT_MAX_RETRIES = 4;

/** Max 32-bit signed integer delay accepted by `setTimeout`. */
const MAX_TIMER_MS = 2_147_483_647;

/** Allowed option keys for generate and embed workers. */
const COMMON_WORKER_KEYS = [
    'kind',
    'model',
    'concurrency',
    'maxBufferSize',
    'limiterOptions',
    'timeoutMs',
    'fetchJob',
    'onJobDone',
    'onAttempt',
    'onIdle',
    'onHalt',
    'onBackoff',
    'onError',
] as const;

const GENERATE_WORKER_KEYS: ReadonlySet<string> = new Set([...COMMON_WORKER_KEYS, 'defaults', 'extra']);
const EMBED_WORKER_KEYS: ReadonlySet<string> = new Set(COMMON_WORKER_KEYS);

/** Allowed keys on job objects returned by `fetchJob`. */
const GENERATE_JOB_KEYS: ReadonlySet<string> = new Set(['job', 'input', 'options']);
const EMBED_JOB_KEYS: ReadonlySet<string> = new Set(['job', 'input', 'task', 'dimensions']);

/** Optional callback keys validated as functions when provided. */
const OPTIONAL_CALLBACKS = ['onJobDone', 'onAttempt', 'onIdle', 'onHalt', 'onBackoff', 'onError'] as const;

// -------------------------------------------------------------------
// --- 3. Exported Functions
// -------------------------------------------------------------------

/**
 * **Creates pull-based worker bound to configured model on `Llm` instance.**
 *
 * - shares live rate, token, and concurrency buckets with `llm`
 * - serializes `fetchJob()` and holds each concurrency slot until `await onJobDone()` settles
 * - supports one-shot `drain()` and long-running `start()` / `wake()` / `stop()` daemon lifecycles
 * - omit type args to infer model name and `job`; `<Job>` skips compile-time model check unless `<Job, ModelName>` is given
 * @throws {TypeError} If `llm` or any worker option is invalid.
 */
export function createLlmWorker<J, M extends string = never>(
    llm: Llm<M>,
    options: LlmGenerateWorkerOptions<M, J>,
): LlmWorker;
export function createLlmWorker<J, M extends string = never>(
    llm: Llm<M>,
    options: LlmEmbedWorkerOptions<M, J>,
): LlmWorker;
export function createLlmWorker<J, M extends string = never>(llm: Llm<M>, options: LlmWorkerOptions<M, J>): LlmWorker;
export function createLlmWorker<J, M extends string = never>(llm: Llm<M>, options: LlmWorkerOptions<M, J>): LlmWorker {
    return createWorker(llm, options, undefined);
}

/**
 * Creates pull-based worker with injected `smart-limit` `Clock`.
 * @throws {TypeError} If `llm`, `clock`, or any worker option is invalid.
 * @internal - exported for testing only
 */
export function createLlmWorkerWithClock<J, M extends string = never>(
    llm: Llm<M>,
    options: LlmWorkerOptions<M, J>,
    clock?: Clock,
): LlmWorker {
    return createWorker(llm, options, clock);
}

// -------------------------------------------------------------------
// --- 4. Private Functions
// -------------------------------------------------------------------

/**
 * Builds pull worker backed by `smart-limit` limiter sharing model and provider buckets.
 * @throws {TypeError} If `llm`, `clock`, or any worker option is invalid.
 */
function createWorker<J, M extends string>(
    llm: Llm<M>,
    options: LlmWorkerOptions<M, J>,
    userClock: Clock | undefined,
): LlmWorker {
    const internals = getLlmInternals(llm);
    if (internals === undefined) {
        throw new TypeError('Invalid value for option "llm": an Llm instance from createLlm');
    }
    if (
        userClock !== undefined &&
        (typeof userClock !== 'object' ||
            userClock === null ||
            typeof userClock.now !== 'function' ||
            typeof userClock.setTimeout !== 'function' ||
            typeof userClock.clearTimeout !== 'function')
    ) {
        throw new TypeError('Invalid value for option "clock"');
    }
    const validated = validateWorkerOptions(internals.entries, internals.shared, options);
    const { entry, kind, effectiveConcurrency, maxBufferSize, mergedLimiterOptions, workerDefaults, workerExtra } =
        validated;

    // snapshot callbacks and timeoutMs so post-creation mutations to options have no effect
    const {
        fetchJob: userFetchJob,
        onJobDone: userOnJobDone,
        onAttempt: userOnAttempt,
        onIdle: userOnIdle,
        onHalt: userOnHalt,
        onBackoff: userOnBackoff,
        onError: userOnError,
        timeoutMs: userTimeoutMs,
    } = options;

    const maxRetries = mergedLimiterOptions.maxRetries ?? DEFAULT_MAX_RETRIES;
    const activeTimeoutMs =
        typeof userTimeoutMs === 'number' && Number.isFinite(userTimeoutMs) && userTimeoutMs > 0
            ? userTimeoutMs
            : undefined;

    let mode: LlmWorkerMode = 'idle';
    let stopRequested = false;
    let abortRequested = false;
    let pendingWake = false;
    let isSleeping = false;
    let isHalted = false;
    let lastStoppedBy: LlmWorkerStopReason | 'error' | undefined;
    let lastNotifiedLockUntil = 0;
    let activeFinishing = 0;
    let currentRunToken: object | undefined;
    let wakeResolver: (() => void) | undefined;
    let activeRunPromise: Promise<Result<LlmWorkerSummary, LimiterError>> | undefined;
    const idleWaiters: (() => void)[] = [];
    const totals = { done: 0, failed: 0, released: 0 };

    const kindConcurrencyBucket = kind === 'embed' ? entry.embedConcurrencyBucket : entry.generateConcurrencyBucket;
    const buckets: Bucket[] = [
        ...entry.providerBuckets,
        ...entry.modelBuckets,
        ...(kindConcurrencyBucket === undefined ? [] : [kindConcurrencyBucket]),
    ];

    function readNow(): number {
        if (userClock === undefined) {
            return Date.now();
        }
        try {
            const now = userClock.now();
            return typeof now === 'number' && Number.isFinite(now) ? now : Date.now();
        } catch {
            return Date.now();
        }
    }

    function reportError(error: unknown, source: LlmWorkerErrorSource, job?: J): void {
        if (userOnError === undefined) {
            return;
        }
        const context: LlmWorkerErrorContext<J> = job === undefined ? { source } : { source, job };
        try {
            userOnError(error, context);
        } catch {
            // onError itself must never crash the worker
        }
    }

    async function safeCallAsync<A extends unknown[]>(
        fn: ((...args: A) => unknown) | undefined,
        source: LlmWorkerErrorSource,
        job: J | undefined,
        ...args: A
    ): Promise<void> {
        if (fn === undefined) {
            return;
        }
        try {
            await fn(...args);
        } catch (err) {
            reportError(err, source, job);
        }
    }

    function resolveIdleWaiters(): void {
        for (const resolve of idleWaiters.splice(0)) {
            resolve();
        }
    }

    const limiterOptions: LimiterOptions<WorkerJob<J>, Answer | LlmProviderEmbedOutput> = {
        ...mergedLimiterOptions,
        concurrency: effectiveConcurrency,
        maxBufferSize,
        buckets,
        // hold worker slot until await onJobDone() settles
        holdSlotUntilJobDone: true,
        ...(userClock === undefined ? {} : { clock: userClock }),
        async fetchJob() {
            let fetched: unknown;
            try {
                fetched = await userFetchJob();
            } catch (err) {
                reportError(err, 'fetchJob');
                throw err;
            }
            if (fetched === null || fetched === undefined) {
                return null;
            }
            if (!isPlainObject(fetched) || !('job' in fetched)) {
                const err = new TypeError('fetchJob must return null, undefined, or an object with a "job" property');
                reportError(err, 'fetchJob');
                throw err;
            }
            const fetchedAt = readNow();
            if (kind === 'embed') {
                return prepareEmbedWorkerJob(entry, fetched as Record<string, unknown>, fetched.job as J, fetchedAt);
            }
            return prepareGenerateWorkerJob(
                entry,
                fetched as Record<string, unknown>,
                fetched.job as J,
                fetchedAt,
                workerDefaults,
                workerExtra,
            );
        },
        async processJob(workerJob, context) {
            if (workerJob.prepError !== undefined) {
                const { prepError } = workerJob;
                return {
                    ok: false,
                    error: { type: 'fatal', message: prepError.message, code: prepError.code, cause: prepError },
                };
            }

            const attemptStart = readNow();
            workerJob.firstAttemptAt ??= attemptStart;

            let attemptSignal = context.signal;
            let timeoutHandle: unknown;
            let onContextAbort: (() => void) | undefined;
            const timerClock = userClock ?? globalThis;
            if (activeTimeoutMs !== undefined) {
                const attemptController = new AbortController();
                attemptSignal = attemptController.signal;
                onContextAbort = () => {
                    attemptController.abort(context.signal.reason);
                };
                if (context.signal.aborted) {
                    onContextAbort();
                } else {
                    context.signal.addEventListener('abort', onContextAbort, { once: true });
                }
                timeoutHandle = timerClock.setTimeout(() => {
                    attemptController.abort(new DOMException('The attempt timed out.', 'TimeoutError'));
                }, activeTimeoutMs);
            }

            let jobResult: JobResult<Answer | LlmProviderEmbedOutput>;
            try {
                if (workerJob.kind === 'embed') {
                    jobResult = await attemptEmbed(entry.adapter, workerJob.inner as EmbedJob, attemptSignal);
                    workerJob.attempts = (workerJob.inner as EmbedJob).attempts;
                } else {
                    jobResult = await attempt(entry.adapter, workerJob.inner as Job, attemptSignal, false);
                    workerJob.attempts = (workerJob.inner as Job).attempts;
                }
            } finally {
                if (timeoutHandle !== undefined) {
                    timerClock.clearTimeout(timeoutHandle as never);
                }
                if (onContextAbort !== undefined) {
                    context.signal.removeEventListener('abort', onContextAbort);
                }
            }
            workerJob.totalAttemptMs += Math.max(0, readNow() - attemptStart);

            const isStopAbort =
                abortRequested && context.signal.aborted && errorName(context.signal.reason) === 'AbortError';
            const isTimeoutAbort =
                !isStopAbort && attemptSignal.aborted && errorName(attemptSignal.reason) === 'TimeoutError';
            const isAdapterTimeout =
                !isStopAbort &&
                !isTimeoutAbort &&
                !jobResult.ok &&
                jobResult.error.type === 'backoff_global' &&
                jobResult.error.code === 'timeout';

            if (isStopAbort) {
                workerJob.abortedByStop = true;
            } else if (!jobResult.ok && (isTimeoutAbort || isAdapterTimeout)) {
                // keep timeouts in backoff_global during provider hangs, but fail individual poison
                // job as fatal once its own timeout count exceeds maxRetries
                workerJob.timeouts += 1;
                let timeoutErr: AttemptError;
                if (isTimeoutAbort) {
                    const reasonMessage =
                        typeof (attemptSignal.reason as { message?: unknown } | undefined)?.message === 'string'
                            ? (attemptSignal.reason as { message: string }).message
                            : 'The attempt timed out.';
                    timeoutErr = { code: 'timeout', message: reasonMessage, retryable: true };
                    if (workerJob.inner !== undefined) {
                        workerJob.inner.lastError = timeoutErr;
                    }
                } else {
                    const cause = jobResult.error.cause as AttemptError | undefined;
                    timeoutErr =
                        cause !== undefined && typeof cause === 'object' && 'code' in cause
                            ? cause
                            : { code: 'timeout', message: jobResult.error.message, retryable: true };
                }
                const errorType = workerJob.timeouts > maxRetries ? 'fatal' : 'backoff_global';
                jobResult = {
                    ok: false,
                    error: {
                        type: errorType,
                        message: timeoutErr.message,
                        code: timeoutErr.code,
                        cause: timeoutErr,
                        ...(jobResult.error.usage === undefined ? {} : { usage: jobResult.error.usage }),
                    },
                };
            }

            return jobResult;
        },
        async onAttempt(workerJob, result, info) {
            if (workerJob.prepError !== undefined) {
                return;
            }
            const limiterStatus = limiter.getStatus();
            const attemptInfo: LlmWorkerAttemptInfo = {
                attempt: info.attempt,
                durationMs: info.durationMs,
                willRetry: info.willRetry,
            };
            if (!result.ok) {
                const causeError = result.error.cause as AttemptError | undefined;
                const attemptErr: AttemptError =
                    causeError !== undefined && typeof causeError === 'object' && 'code' in causeError
                        ? causeError
                        : { code: 'unexpected', message: result.error.message, retryable: false };
                attemptInfo.error = toWorkerError(entry, workerJob, attemptErr);
            }

            const now = readNow();
            if (
                !result.ok &&
                result.error.type === 'backoff_global' &&
                limiterStatus.state === 'locked' &&
                limiterStatus.lockUntil > lastNotifiedLockUntil &&
                limiterStatus.lockUntil > now
            ) {
                lastNotifiedLockUntil = limiterStatus.lockUntil;
                if (attemptInfo.error !== undefined) {
                    const backoffInfo: LlmWorkerBackoffInfo = {
                        lockedUntil: limiterStatus.lockUntil,
                        waitMs: Math.max(0, limiterStatus.lockUntil - now),
                        error: attemptInfo.error,
                    };
                    await safeCallAsync(userOnBackoff, 'onBackoff', workerJob.userJob, backoffInfo);
                }
            } else if (limiterStatus.state === 'running') {
                lastNotifiedLockUntil = 0;
            }

            await safeCallAsync(userOnAttempt, 'onAttempt', workerJob.userJob, workerJob.userJob, attemptInfo);
        },
        async onJobDone(workerJob, outcome) {
            activeFinishing += 1;
            try {
                const effectiveStatus = workerJob.prepError !== undefined ? 'failed' : outcome.status;
                totals[effectiveStatus] += 1;
                if (userOnJobDone === undefined) {
                    return;
                }
                const finishedAt = readNow();
                const attemptMs = workerJob.firstAttemptAt !== undefined ? workerJob.totalAttemptMs : 0;
                const waitMs =
                    workerJob.firstAttemptAt !== undefined
                        ? Math.max(0, finishedAt - workerJob.fetchedAt - attemptMs)
                        : Math.max(0, finishedAt - workerJob.fetchedAt);

                const mapped = mapJobOutcome(entry, workerJob, outcome);
                const info: LlmWorkerJobInfo = {
                    status: effectiveStatus,
                    reason: mapped.reason,
                    attempts: workerJob.attempts,
                    waitMs,
                    attemptMs,
                };
                if (workerJob.kind === 'embed') {
                    await safeCallAsync(
                        userOnJobDone as LlmEmbedWorkerOptions<M, J>['onJobDone'],
                        'onJobDone',
                        workerJob.userJob,
                        workerJob.userJob,
                        mapped.result as Result<LlmEmbedOutput, LlmError>,
                        info,
                    );
                } else {
                    await safeCallAsync(
                        userOnJobDone as LlmGenerateWorkerOptions<M, J>['onJobDone'],
                        'onJobDone',
                        workerJob.userJob,
                        workerJob.userJob,
                        mapped.result as Result<LlmOutput, LlmError>,
                        info,
                    );
                }
            } finally {
                activeFinishing = Math.max(0, activeFinishing - 1);
            }
        },
    };

    const limiter = createLimiter(limiterOptions);

    function finishRun(runToken: object): void {
        if (currentRunToken !== runToken) {
            return;
        }
        currentRunToken = undefined;
        isSleeping = false;
        mode = 'idle';
        activeRunPromise = undefined;
        resolveIdleWaiters();
    }

    async function runDrain(
        runToken: object,
        startOptions?: { force?: boolean },
    ): Promise<Result<LlmWorkerSummary, LimiterError>> {
        try {
            const res = await limiter.start(startOptions);
            if (!res.ok) {
                lastStoppedBy = 'error';
                isHalted = true;
                finishRun(runToken);
                await safeCallAsync(userOnHalt, 'onHalt', undefined, res.error);
                return res;
            }
            const summary: LlmWorkerSummary = { ...totals, stoppedBy: res.data.stoppedBy };
            lastStoppedBy = summary.stoppedBy;
            if (summary.stoppedBy === 'max_wait_exceeded') {
                isHalted = true;
                finishRun(runToken);
                await safeCallAsync(userOnHalt, 'onHalt', undefined, createLimiterError('MAX_WAIT_EXCEEDED'));
            }
            return { ok: true, data: summary };
        } finally {
            finishRun(runToken);
        }
    }

    async function runDaemon(
        runToken: object,
        startOptions?: { force?: boolean },
    ): Promise<Result<LlmWorkerSummary, LimiterError>> {
        let first = true;
        try {
            while (true) {
                const res = await limiter.start(first ? startOptions : undefined);
                first = false;
                if (!res.ok) {
                    lastStoppedBy = 'error';
                    isHalted = true;
                    finishRun(runToken);
                    await safeCallAsync(userOnHalt, 'onHalt', undefined, res.error);
                    return res;
                }
                lastStoppedBy = res.data.stoppedBy;

                if (res.data.stoppedBy === 'max_wait_exceeded') {
                    const summary: LlmWorkerSummary = { ...totals, stoppedBy: 'max_wait_exceeded' };
                    isHalted = true;
                    finishRun(runToken);
                    await safeCallAsync(userOnHalt, 'onHalt', undefined, createLimiterError('MAX_WAIT_EXCEEDED'));
                    return { ok: true, data: summary };
                }
                if (stopRequested) {
                    lastStoppedBy = 'stop';
                    return { ok: true, data: { ...totals, stoppedBy: 'stop' } };
                }

                if (pendingWake) {
                    pendingWake = false;
                    continue;
                }

                await safeCallAsync(userOnIdle, 'onIdle', undefined);

                if (stopRequested) {
                    lastStoppedBy = 'stop';
                    return { ok: true, data: { ...totals, stoppedBy: 'stop' } };
                }
                if (pendingWake) {
                    pendingWake = false;
                    continue;
                }

                isSleeping = true;
                const sleepPromise = new Promise<void>((resolve) => {
                    wakeResolver = resolve;
                });
                resolveIdleWaiters();
                await sleepPromise;
                wakeResolver = undefined;
                isSleeping = false;

                if (stopRequested) {
                    lastStoppedBy = 'stop';
                    return { ok: true, data: { ...totals, stoppedBy: 'stop' } };
                }
                pendingWake = false;
            }
        } finally {
            finishRun(runToken);
        }
    }

    function resetRunState(nextMode: 'drain' | 'daemon'): object {
        const runToken = {};
        currentRunToken = runToken;
        mode = nextMode;
        stopRequested = false;
        abortRequested = false;
        pendingWake = false;
        isSleeping = false;
        isHalted = false;
        lastStoppedBy = undefined;
        lastNotifiedLockUntil = 0;
        totals.done = 0;
        totals.failed = 0;
        totals.released = 0;
        return runToken;
    }

    function drain(startOptions?: { force?: boolean }): Promise<Result<LlmWorkerSummary, LimiterError>> {
        if (mode !== 'idle') {
            return Promise.resolve({ ok: false, error: createLimiterError('ALREADY_RUNNING') });
        }
        const runToken = resetRunState('drain');
        activeRunPromise = runDrain(runToken, startOptions);
        return activeRunPromise;
    }

    function start(startOptions?: { force?: boolean }): Promise<Result<LlmWorkerSummary, LimiterError>> {
        if (mode !== 'idle') {
            return Promise.resolve({ ok: false, error: createLimiterError('ALREADY_RUNNING') });
        }
        const runToken = resetRunState('daemon');
        activeRunPromise = runDaemon(runToken, startOptions);
        return activeRunPromise;
    }

    function wake(): LlmWorkerStatus {
        if (mode === 'daemon') {
            if (wakeResolver !== undefined) {
                const resolve = wakeResolver;
                wakeResolver = undefined;
                isSleeping = false;
                resolve();
            } else if (!limiter.isIdle()) {
                limiter.wake();
            } else {
                pendingWake = true;
            }
        } else if (mode === 'drain' && !limiter.isIdle()) {
            limiter.wake();
        }
        return getStatus();
    }

    function stop(stopOptions?: { abort?: boolean }): Promise<Result<LlmWorkerSummary, LimiterError>> {
        if (mode === 'idle' || activeRunPromise === undefined) {
            return Promise.resolve({
                ok: true,
                data: { done: 0, failed: 0, released: 0, stoppedBy: 'stop' },
            });
        }
        stopRequested = true;
        if (stopOptions?.abort === true) {
            abortRequested = true;
        }
        if (wakeResolver !== undefined) {
            const resolve = wakeResolver;
            wakeResolver = undefined;
            isSleeping = false;
            resolve();
        }
        void limiter.stop(stopOptions);
        return activeRunPromise;
    }

    function isIdle(): boolean {
        return mode === 'idle' || isSleeping;
    }

    function whenIdle(): Promise<void> {
        if (isIdle()) {
            return Promise.resolve();
        }
        return new Promise<void>((resolve) => {
            idleWaiters.push(resolve);
        });
    }

    function getStatus(): LlmWorkerStatus {
        const ls = limiter.getStatus();
        let state: LlmWorkerState;
        if (isHalted) {
            state = 'halted';
        } else if (mode === 'idle') {
            state = lastStoppedBy === 'stop' ? 'stopped' : 'idle';
        } else if (stopRequested || ls.state === 'stopping') {
            state = 'stopping';
        } else if (isSleeping) {
            state = 'idle';
        } else if (ls.state === 'locked') {
            state = 'backoff';
        } else if (ls.state === 'probing') {
            state = 'probing';
        } else {
            state = 'running';
        }
        return {
            state,
            mode,
            inFlight: ls.running,
            finishing: activeFinishing,
            buffered: ls.buffered,
            lockedUntil: ls.lockUntil,
            lastStoppedBy,
            totals: { ...totals },
        };
    }

    return { drain, start, wake, stop, whenIdle, isIdle, getStatus };
}

/**
 * Validates `createLlmWorker` options and resolves concurrency and defaults.
 * @throws {TypeError} If any worker option is invalid or model does not support embeddings.
 */
function validateWorkerOptions<J, M extends string>(
    entries: ReadonlyMap<string, ModelEntry>,
    shared: SharedSettings,
    options: LlmWorkerOptions<M, J>,
): {
    entry: ModelEntry;
    kind: LlmWorkerKind;
    effectiveConcurrency: number;
    maxBufferSize: number;
    mergedLimiterOptions: NonNullable<LlmWorkerOptions<M, J>['limiterOptions']>;
    workerDefaults: LlmDefaults | undefined;
    workerExtra: Record<string, unknown> | undefined;
} {
    if (!isPlainObject(options)) {
        throw new TypeError('Invalid value for option "options"');
    }
    const kindValue: unknown = options.kind;
    if (kindValue !== undefined && kindValue !== 'generate' && kindValue !== 'embed') {
        throw new TypeError('Invalid value for option "kind": "generate" or "embed"');
    }
    const kind: LlmWorkerKind = kindValue ?? 'generate';
    checkKeys(options, kind === 'embed' ? EMBED_WORKER_KEYS : GENERATE_WORKER_KEYS, '');

    if (typeof options.model !== 'string' || options.model === '') {
        throw new TypeError('Invalid value for option "model"');
    }
    const entry = entries.get(options.model);
    if (entry === undefined) {
        throw new TypeError(`Invalid value for option "model": ${options.model} is not configured`);
    }
    if (kind === 'embed' && !entry.capabilities.embeddings.supported) {
        throw new TypeError(`Model "${entry.name}" does not support embeddings`);
    }
    if (typeof options.fetchJob !== 'function') {
        throw new TypeError('Invalid value for option "fetchJob": a function');
    }
    for (const key of OPTIONAL_CALLBACKS) {
        if (options[key] !== undefined && typeof options[key] !== 'function') {
            throw new TypeError(`Invalid value for option "${key}": a function`);
        }
    }
    if (options.concurrency !== undefined && (!Number.isInteger(options.concurrency) || options.concurrency < 1)) {
        throw new TypeError('Invalid value for option "concurrency"');
    }
    if (
        options.maxBufferSize !== undefined &&
        options.maxBufferSize !== Number.POSITIVE_INFINITY &&
        (!Number.isInteger(options.maxBufferSize) || options.maxBufferSize < 1)
    ) {
        throw new TypeError('Invalid value for option "maxBufferSize"');
    }
    validateLimiterOptions(options.limiterOptions);
    const { timeoutMs } = options;
    if (
        timeoutMs !== undefined &&
        timeoutMs !== false &&
        timeoutMs !== 0 &&
        timeoutMs !== Number.POSITIVE_INFINITY &&
        (typeof timeoutMs !== 'number' || !Number.isFinite(timeoutMs) || timeoutMs <= 0 || timeoutMs > MAX_TIMER_MS)
    ) {
        throw new TypeError('Invalid value for option "timeoutMs"');
    }
    let workerDefaults: LlmDefaults | undefined;
    let workerExtra: Record<string, unknown> | undefined;
    if (kind === 'generate') {
        const gen = options as LlmGenerateWorkerOptions<M, J>;
        if (gen.defaults !== undefined) {
            validateDefaults(gen.defaults, 'defaults');
            workerDefaults = copyPlain(gen.defaults, 'defaults');
        }
        if (gen.extra !== undefined) {
            validateExtra(entry.adapter, gen.extra, 'extra');
            workerExtra = copyPlain(gen.extra, 'extra');
        }
    }

    const cap = Math.min(
        entry.modelConcurrency ?? Number.POSITIVE_INFINITY,
        entry.providerConcurrency ?? Number.POSITIVE_INFINITY,
    );
    const effectiveConcurrency =
        options.concurrency !== undefined
            ? Math.min(options.concurrency, cap)
            : Number.isFinite(cap)
              ? cap
              : DEFAULT_WORKER_CONCURRENCY;

    return {
        entry,
        kind,
        effectiveConcurrency,
        maxBufferSize: options.maxBufferSize ?? effectiveConcurrency + 1,
        mergedLimiterOptions: mergeLimiterOptions(shared.limiterOptions, options.limiterOptions),
        workerDefaults,
        workerExtra,
    };
}

/** Merges worker limiter overrides over shared `createLlm` options, skipping `undefined` values. */
function mergeLimiterOptions(base: LlmLimiterOptions, override: LlmLimiterOptions | undefined): LlmLimiterOptions {
    const merged: Record<string, unknown> = { ...base };
    if (override !== undefined) {
        for (const [key, value] of Object.entries(override)) {
            if (value !== undefined) {
                merged[key] = value;
            }
        }
    }
    return merged as LlmLimiterOptions;
}

/** Prepares generate job for `smart-limit`, wrapping per-job validation failures as zero-cost fatal jobs. */
function prepareGenerateWorkerJob<J>(
    entry: ModelEntry,
    fetched: Record<string, unknown>,
    userJob: J,
    fetchedAt: number,
    workerDefaults: LlmDefaults | undefined,
    workerExtra: Record<string, unknown> | undefined,
): { job: GenerateWorkerJob<J>; cost: { requests?: number; tokens: number } } {
    const base: GenerateWorkerJob<J> = {
        kind: 'generate',
        userJob,
        fetchedAt,
        totalAttemptMs: 0,
        attempts: 0,
        timeouts: 0,
        abortedByStop: false,
    };
    function fail(error: LlmError): { job: GenerateWorkerJob<J>; cost: { requests: number; tokens: number } } {
        base.prepError = { ...error, ...namesOf(entry) };
        return { job: base, cost: { requests: 0, tokens: 0 } };
    }
    try {
        checkKeys(fetched, GENERATE_JOB_KEYS, '');
        const rawOptions = fetched.options;
        if (rawOptions !== undefined && !isPlainObject(rawOptions)) {
            throw new TypeError('Invalid value for option "options": an object');
        }
        const opts = (rawOptions ?? {}) as Record<string, unknown>;
        if ('signal' in opts) {
            throw new TypeError('Option "signal" is not supported by createLlmWorker');
        }
        if ('batch' in opts && opts.batch !== undefined && opts.batch !== false) {
            throw new TypeError('Option "batch" is not supported by createLlmWorker');
        }
        const { batch: _batch, ...cleanOpts } = opts;
        const call = toModelCall(fetched.input as never, cleanOpts as never, entry.name);
        if (!call.ok) {
            return fail(call.error);
        }
        const prepared = prepareModelJob(entry, call.data.request, call.data.options.extra, {
            workerDefaults,
            workerExtra,
            disableBatchDefault: true,
        });
        if (!prepared.ok) {
            return fail(prepared.error);
        }
        base.inner = prepared.data.job;
        base.settings = prepared.data.settings;
        return { job: base, cost: { tokens: prepared.data.tokens } };
    } catch (error) {
        return fail({ code: 'invalid_request', message: errorMessage(error), retryable: false });
    }
}

/** Prepares embed job for `smart-limit`, wrapping per-job validation failures as zero-cost fatal jobs. */
function prepareEmbedWorkerJob<J>(
    entry: ModelEntry,
    fetched: Record<string, unknown>,
    userJob: J,
    fetchedAt: number,
): { job: EmbedWorkerJob<J>; cost: { requests?: number; tokens: number } } {
    const base: EmbedWorkerJob<J> = {
        kind: 'embed',
        userJob,
        fetchedAt,
        totalAttemptMs: 0,
        attempts: 0,
        timeouts: 0,
        abortedByStop: false,
    };
    function fail(error: LlmError): { job: EmbedWorkerJob<J>; cost: { requests: number; tokens: number } } {
        base.prepError = { ...error, ...namesOf(entry) };
        return { job: base, cost: { requests: 0, tokens: 0 } };
    }
    try {
        checkKeys(fetched, EMBED_JOB_KEYS, '');
        const { inputs, fields } = validateEmbedRequestFields(fetched.input, fetched.task, fetched.dimensions, true);
        const { maxInputs } = entry.capabilities.embeddings;
        if (inputs.length > maxInputs) {
            throw new TypeError(`Invalid value for option "input": at most ${maxInputs} texts per embed job`);
        }
        base.inner = { request: { model: entry.model, input: inputs, ...fields }, attempts: 0 };
        return { job: base, cost: { tokens: estimateEmbedTokens(inputs, entry.charsPerToken) } };
    } catch (error) {
        return fail({ code: 'invalid_request', message: errorMessage(error), retryable: false });
    }
}

/** Maps `smart-limit` job outcome to typed `Result` and `LlmWorkerDoneReason`. */
function mapJobOutcome<J>(
    entry: ModelEntry,
    workerJob: WorkerJob<J>,
    outcome: JobOutcome<Answer | LlmProviderEmbedOutput>,
): { result: Result<LlmOutput | LlmEmbedOutput, LlmError>; reason: LlmWorkerDoneReason } {
    const names = namesOf(entry);
    if (outcome.ok) {
        if (workerJob.kind === 'embed') {
            const data = outcome.data as LlmProviderEmbedOutput;
            return {
                reason: 'completed',
                result: {
                    ok: true,
                    data: {
                        embeddings: data.embeddings,
                        ...names,
                        model: data.model,
                        usage: data.usage,
                        ms: data.ms,
                        calls: 1,
                        attempts: workerJob.attempts,
                    },
                },
            };
        }
        const data = outcome.data as Answer;
        return {
            reason: 'completed',
            result: {
                ok: true,
                data: {
                    ...data,
                    ...names,
                    settings: workerJob.settings as LlmSettings,
                    attempts: workerJob.attempts,
                },
            },
        };
    }

    const { error } = outcome;
    let reason: LlmWorkerDoneReason;
    if (outcome.status === 'released') {
        if (error.code === 'MAX_WAIT_EXCEEDED') {
            reason = 'max_wait_exceeded';
        } else if (error.code === 'ABORTED' || workerJob.abortedByStop) {
            reason = 'aborted';
        } else {
            reason = 'stopped';
        }
    } else if (error.code === 'COST_EXCEEDS_LIMIT') {
        reason = 'cost_exceeds_limit';
    } else if (error.code === 'MAX_WAIT_EXCEEDED') {
        reason = 'max_wait_exceeded';
    } else {
        reason = 'error';
    }

    if (workerJob.prepError !== undefined) {
        return { reason: 'error', result: { ok: false, error: workerJob.prepError } };
    }

    if (workerJob.abortedByStop) {
        const abortedErr: AttemptError = { code: 'aborted', message: 'Aborted', retryable: false };
        return {
            reason,
            result: { ok: false, error: toWorkerError(entry, workerJob, abortedErr) },
        };
    }

    const mapped =
        error.code === 'COST_EXCEEDS_LIMIT'
            ? { code: 'limiter' as const, message: error.message, retryable: false, limiterCode: error.code }
            : fromLimiterError(error, workerJob.inner ?? {});

    return {
        reason,
        result: { ok: false, error: toWorkerError(entry, workerJob, mapped) },
    };
}

/** Converts `AttemptError` into public `LlmError` for generate or embed worker jobs. */
function toWorkerError<J>(entry: ModelEntry, workerJob: WorkerJob<J>, error: AttemptError): LlmError {
    if (workerJob.kind === 'generate' && workerJob.settings !== undefined) {
        return toCallError(entry, error, workerJob.settings, workerJob.attempts);
    }
    const { output: _output, ...rest } = error;
    return { ...rest, ...namesOf(entry), attempts: workerJob.attempts };
}

/** Extracts `name` from abort/timeout reason without `instanceof` (realm-safe). */
function errorName(reason: unknown): string | undefined {
    if (typeof reason !== 'object' || reason === null || !('name' in reason)) {
        return undefined;
    }
    const { name } = reason as { name: unknown };
    return typeof name === 'string' ? name : undefined;
}
