// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

import {
    type Bucket,
    createConcurrencyBucket,
    createQueue,
    type JobError,
    type JobErrorType,
    type JobOutcome,
    type JobResult,
    type LimiterError,
    type PushOptions,
    type Queue,
} from 'smart-limit';
import { resolveCapabilities, validateSupport } from './capabilities.js';
import {
    createLimitBuckets,
    estimateTokens,
    validateCharsPerToken,
    validateLimiterOptions,
    validateLimits,
} from './limits.js';
import {
    applyDefaults,
    checkKeys,
    copyPlain,
    isPlainObject,
    type PreparedRequest,
    prepareRequest,
    validateDefaults,
    validateRequest,
} from './request.js';
import { findSchemaMismatch, parseJsonText, removeOptionalNulls, stripJsonObjectEcho } from './schema.js';
import type {
    Llm,
    LlmCallOptions,
    LlmConfig,
    LlmContentPart,
    LlmDefaults,
    LlmEmbedInput,
    LlmEmbedOutput,
    LlmEmbedRequest,
    LlmEmbedTask,
    LlmError,
    LlmLimiterOptions,
    LlmMessage,
    LlmModel,
    LlmModelCall,
    LlmModelInfo,
    LlmModelInput,
    LlmModelNames,
    LlmModelOptions,
    LlmModelSpec,
    LlmOutput,
    LlmProvider,
    LlmProviderEmbedOutput,
    LlmProviderEmbedRequest,
    LlmProviderError,
    LlmProviderOutput,
    LlmProviderSpec,
    LlmRequest,
    LlmSettings,
    Result,
} from './types.js';

// -------------------------------------------------------------------
// --- 1. Types
// -------------------------------------------------------------------

/**
 * Configured model entry with queues and live buckets for normal, batch, and embedding calls.
 * @internal
 */
export type ModelEntry = LlmModel & {
    adapter: LlmProvider;
    defaults: (LlmDefaults | undefined)[];
    extras: Record<string, unknown>[];
    providerBuckets: readonly Bucket[];
    modelBuckets: readonly Bucket[];
    providerConcurrency: number | undefined;
    modelConcurrency: number | undefined;
    generateConcurrencyBucket: Bucket | undefined;
    embedConcurrencyBucket: Bucket | undefined;
    queue: Queue<Job, Answer>;
    batchQueue: Queue<Job, Answer>;
    embedQueue: Queue<EmbedJob, LlmProviderEmbedOutput>;
    charsPerToken: number;
};

/**
 * One provider call within an embedding request.
 * @internal
 */
export type EmbedJob = { request: LlmProviderEmbedRequest; attempts: number; lastError?: AttemptError };

/**
 * Shared configuration settings applied across providers.
 * @internal
 */
export type SharedSettings = {
    defaults: LlmDefaults | undefined;
    limiterOptions: LlmLimiterOptions;
    charsPerToken: number;
};

/**
 * One queued generation request attempt.
 * @internal
 */
export type Job = {
    prepared: PreparedRequest;
    extra: Record<string, unknown>;
    attempts: number;
    lastError?: AttemptError;
};

/**
 * Provider attempt output with checked JSON value.
 * @internal
 */
export type Answer = LlmProviderOutput & { json?: unknown };

/**
 * Provider attempt error, including JSON schema validation errors.
 * @internal
 */
export type AttemptError = Omit<LlmProviderError, 'output'> & { output?: Answer };

/**
 * Internal state exposed from `createLlm` to `createLlmWorker`.
 * @internal
 */
export type LlmInternals = {
    entries: ReadonlyMap<string, ModelEntry>;
    shared: SharedSettings;
};

// -------------------------------------------------------------------
// --- 2. Constants
// -------------------------------------------------------------------

/** Members of `LlmConfig`, `LlmProviderSpec`, `LlmModelSpec` and the call options. */
const CONFIG_KEYS: ReadonlySet<string> = new Set(['defaults', 'limiterOptions', 'charsPerToken', 'providers']);
const PROVIDER_KEYS: ReadonlySet<string> = new Set([
    'adapter',
    'defaults',
    'sharedLimits',
    'charsPerToken',
    'extra',
    'models',
]);
const MODEL_KEYS: ReadonlySet<string> = new Set([
    'model',
    'defaults',
    'modelLimits',
    'charsPerToken',
    'capabilities',
    'extra',
]);
const CALL_OPTION_KEYS: ReadonlySet<string> = new Set(['signal', 'extra']);

/** Allowed keys for embedding requests, inputs, and options. */
const EMBED_KEYS: ReadonlySet<string> = new Set(['model', 'input', 'task', 'dimensions']);
const EMBED_INPUT_KEYS: ReadonlySet<string> = new Set(['text', 'title']);
const EMBED_OPTION_KEYS: ReadonlySet<string> = new Set(['signal']);

/** Members of the `listModels` options. */
const LIST_OPTION_KEYS: ReadonlySet<string> = new Set(['signal']);

/** Values of `LlmEmbedTask`. */
const EMBED_TASKS: ReadonlySet<unknown> = new Set(['query', 'document', 'similarity', 'classification', 'clustering']);

/** Token count fields of `LlmUsage`. */
const USAGE_KEYS: readonly string[] = ['inputTokens', 'outputTokens', 'reasoningTokens'];

/** Token count fields of embedding usage. */
const EMBED_USAGE_KEYS: readonly string[] = ['inputTokens'];

/** Request fields copied unchanged into settings. */
const SETTING_FIELDS = [
    'temperature',
    'top_p',
    'max_tokens',
    'seed',
    'stop',
    'reasoning_effort',
    'tool_choice',
    'web_search',
    'batch',
] as const;

/** Reserved property names disallowed as model names. */
const RESERVED_NAMES: ReadonlySet<string> = new Set([
    'generate',
    'embed',
    'models',
    'listModels',
    'then',
    'toJSON',
    ...Object.getOwnPropertyNames(Object.prototype),
]);

/** Default concurrency when model concurrency limit is omitted. */
const UNLIMITED_CONCURRENCY = Number.POSITIVE_INFINITY;

/** Unbounded queue buffer allowing sleeping retries without blocking active slots. */
const UNLIMITED_BUFFER = Number.POSITIVE_INFINITY;

/** Default character-to-token divisor. */
const DEFAULT_CHARS_PER_TOKEN = 4;

/** Lowest HTTP status indicating server error (5xx). */
const MIN_SERVER_ERROR_STATUS = 500;

/** Limiter codes of halted queue: wait or lock past `maxWaitMs`, or stop. */
const HALT_CODES: ReadonlySet<string> = new Set(['MAX_WAIT_EXCEEDED', 'STOPPED']);

/** Retryable error codes signaling outage: lock queue behind single probe. */
const GLOBAL_ERROR_CODES: ReadonlySet<string> = new Set(['rate_limited', 'network', 'timeout']);

/** WeakMap linking public `Llm` instances to their internal entries and shared settings. */
const llmInternals = new WeakMap<object, LlmInternals>();

// -------------------------------------------------------------------
// --- 3. Exported Functions
// -------------------------------------------------------------------

/**
 * **Creates multi-provider LLM instance**: routes named models through shared queues and limits.
 *
 * - routes calls by configured model name across adapters with layered defaults
 * - attaches direct callable model methods: `llm.flash(input, options)`
 * - enforces per-model and shared rate/concurrency limits via smart-limit queues
 * - manages separate batch and embedding queues with retry backoff and rate limit locks
 * @throws {TypeError} If configuration options are invalid or contain reserved names.
 */
export function createLlm<const C extends LlmConfig>(config: C): Llm<LlmModelNames<C>> {
    checkKeys(config, CONFIG_KEYS, '');
    if (config.defaults !== undefined) {
        validateDefaults(config.defaults, 'defaults');
    }
    validateLimiterOptions(config.limiterOptions);
    const charsPerToken = validateCharsPerToken(config.charsPerToken, 'charsPerToken') ?? DEFAULT_CHARS_PER_TOKEN;
    // deep clone configuration to prevent external mutations from affecting calls
    const shared: SharedSettings = {
        defaults: copyPlain(config.defaults, 'defaults'),
        limiterOptions: config.limiterOptions ?? {},
        charsPerToken,
    };
    if (!isPlainObject(config.providers) || Object.keys(config.providers).length === 0) {
        throw new TypeError('Invalid value for option "providers"');
    }
    const entries = new Map<string, ModelEntry>();
    for (const [providerName, spec] of Object.entries<LlmProviderSpec>(config.providers)) {
        for (const entry of createProviderEntries(providerName, spec, shared)) {
            if (entries.has(entry.name) || RESERVED_NAMES.has(entry.name)) {
                const reason = entries.has(entry.name) ? 'the name is taken' : `${entry.name} is reserved`;
                throw new TypeError(
                    `Invalid value for option "providers.${providerName}.models.${entry.name}": ${reason}`,
                );
            }
            entries.set(entry.name, entry);
        }
    }
    const adapters = new Map(
        Object.entries<LlmProviderSpec>(config.providers).map(([name, spec]) => [name, spec.adapter]),
    );
    const llm: Record<string, unknown> = {
        models: [...entries.values()].map(({ name, provider, model, capabilities }) => ({
            name,
            provider,
            model,
            capabilities: copyPlain(capabilities),
        })),
        generate(request: LlmRequest, options: LlmCallOptions = {}) {
            return generate(entries, request, options);
        },
        embed(request: LlmEmbedRequest, options: { signal?: AbortSignal } = {}) {
            return embed(entries, request, options);
        },
        listModels(provider: string, options: { signal?: AbortSignal } = {}) {
            return listModels(adapters, provider, options);
        },
    };
    for (const entry of entries.values()) {
        // define own property so model names cannot collide with object prototype setters
        Object.defineProperty(llm, entry.name, { value: createModelCall(entries, entry), enumerable: true });
    }
    llmInternals.set(llm, { entries, shared });
    return llm as Llm<LlmModelNames<C>>;
}

/**
 * Returns internal entries and shared settings for an `Llm` instance, or `undefined` if not created by `createLlm`.
 * @internal
 */
export function getLlmInternals(llm: unknown): LlmInternals | undefined {
    return typeof llm === 'object' && llm !== null ? llmInternals.get(llm) : undefined;
}

// -------------------------------------------------------------------
// --- 4. Private Functions
// -------------------------------------------------------------------

/**
 * Creates model entries and queues for provider.
 * @throws {TypeError} If provider configuration, adapter, provider name or model name is invalid.
 */
function createProviderEntries(providerName: string, spec: LlmProviderSpec, shared: SharedSettings): ModelEntry[] {
    if (providerName === '') {
        throw new TypeError('Invalid value for option "providers": an empty provider name');
    }
    const option = `providers.${providerName}`;
    checkKeys(spec, PROVIDER_KEYS, `${option}.`);
    const { adapter } = spec;
    if (
        !isPlainObject(adapter) ||
        typeof adapter.generate !== 'function' ||
        typeof adapter.name !== 'string' ||
        !isOptionalFunction(adapter.listModels) ||
        !isOptionalFunction(adapter.validateExtra) ||
        !isOptionalFunction(adapter.mergeExtra) ||
        !isOptionalFunction(adapter.embed) ||
        !(
            adapter.maxEmbedInputs === undefined ||
            (Number.isInteger(adapter.maxEmbedInputs) && adapter.maxEmbedInputs > 0)
        )
    ) {
        throw new TypeError(`Invalid value for option "${option}.adapter"`);
    }
    validateSupport(adapter.supports, `${option}.adapter.supports`);
    if (adapter.supports.embeddings === true && adapter.embed === undefined) {
        throw new TypeError(`Invalid value for option "${option}.adapter": supports embeddings without embed`);
    }
    if (spec.defaults !== undefined) {
        validateDefaults(spec.defaults, `${option}.defaults`);
    }
    if (spec.sharedLimits !== undefined) {
        validateLimits(spec.sharedLimits, `${option}.sharedLimits`);
    }
    const providerChars = validateCharsPerToken(spec.charsPerToken, `${option}.charsPerToken`);
    validateExtra(adapter, spec.extra, `${option}.extra`);
    if (!isPlainObject(spec.models) || Object.keys(spec.models).length === 0) {
        throw new TypeError(`Invalid value for option "${option}.models"`);
    }
    const providerBuckets = createLimitBuckets(spec.sharedLimits, `${option}.sharedLimits`, true);
    const providerConcurrency = spec.sharedLimits?.concurrency;
    return Object.entries<string | LlmModelSpec>(spec.models).map(([name, entry]) => {
        if (name === '') {
            throw new TypeError(`Invalid value for option "${option}.models": an empty model name`);
        }
        const modelOption = `${option}.models.${name}`;
        const model = toModelSpec(entry, modelOption);
        validateExtra(adapter, model.extra, `${modelOption}.extra`);
        const buckets = createLimitBuckets(model.modelLimits, `${modelOption}.modelLimits`, false);
        const concurrency = model.modelLimits?.concurrency ?? UNLIMITED_CONCURRENCY;
        const modelConcurrency = model.modelLimits?.concurrency;
        const generateConcurrencyBucket =
            modelConcurrency === undefined ? undefined : createConcurrencyBucket(modelConcurrency);
        const embedConcurrencyBucket =
            modelConcurrency === undefined ? undefined : createConcurrencyBucket(modelConcurrency);
        return {
            name,
            provider: providerName,
            model: model.model,
            capabilities: copyPlain(
                resolveCapabilities(
                    model.capabilities,
                    adapter.supports,
                    adapter.name,
                    `${modelOption}.capabilities`,
                    adapter.maxEmbedInputs,
                ),
            ),
            adapter,
            defaults: [
                shared.defaults,
                copyPlain(spec.defaults, `${option}.defaults`),
                copyPlain(model.defaults, `${modelOption}.defaults`),
            ],
            extras: [
                copyPlain(spec.extra ?? {}, `${option}.extra`),
                copyPlain(model.extra ?? {}, `${modelOption}.extra`),
            ],
            providerBuckets,
            modelBuckets: buckets,
            providerConcurrency,
            modelConcurrency,
            generateConcurrencyBucket,
            embedConcurrencyBucket,
            queue: createQueue<Job, Answer>({
                ...shared.limiterOptions,
                concurrency,
                maxBufferSize: UNLIMITED_BUFFER,
                buckets: [
                    ...providerBuckets,
                    ...buckets,
                    ...(generateConcurrencyBucket === undefined ? [] : [generateConcurrencyBucket]),
                ],
                processJob: (job, context) => attempt(adapter, job, context.signal, false),
            }),
            batchQueue: createQueue<Job, Answer>({
                ...shared.limiterOptions,
                concurrency,
                maxBufferSize: UNLIMITED_BUFFER,
                processJob: (job, context) => attempt(adapter, job, context.signal, true),
            }),
            embedQueue: createQueue<EmbedJob, LlmProviderEmbedOutput>({
                ...shared.limiterOptions,
                concurrency,
                maxBufferSize: UNLIMITED_BUFFER,
                buckets: [
                    ...providerBuckets,
                    ...buckets,
                    ...(embedConcurrencyBucket === undefined ? [] : [embedConcurrencyBucket]),
                ],
                processJob: (job, context) => attemptEmbed(adapter, job, context.signal),
            }),
            charsPerToken: model.charsPerToken ?? providerChars ?? shared.charsPerToken,
        };
    });
}

/**
 * Normalizes model specification object.
 * @throws {TypeError} If model entry configuration is invalid.
 */
function toModelSpec(entry: string | LlmModelSpec, option: string): LlmModelSpec {
    if (typeof entry === 'string') {
        if (entry === '') {
            throw new TypeError(`Invalid value for option "${option}"`);
        }
        return { model: entry };
    }
    checkKeys(entry, MODEL_KEYS, `${option}.`);
    if (typeof entry.model !== 'string' || entry.model === '') {
        throw new TypeError(`Invalid value for option "${option}.model"`);
    }
    if (entry.defaults !== undefined) {
        validateDefaults(entry.defaults, `${option}.defaults`);
    }
    if (entry.modelLimits !== undefined) {
        validateLimits(entry.modelLimits, `${option}.modelLimits`);
    }
    validateCharsPerToken(entry.charsPerToken, `${option}.charsPerToken`);
    return entry;
}

/** Executes request through model queue; never throws or rejects. */
async function generate(
    entries: ReadonlyMap<string, ModelEntry>,
    request: LlmRequest,
    options: LlmCallOptions,
): Promise<Result<LlmOutput, LlmError>> {
    const checked = checkCall(entries, request, options);
    if (!checked.ok) {
        return checked;
    }
    const { entry } = checked.data;
    const prepared = prepareModelJob(entry, request, options.extra, { validated: true });
    if (!prepared.ok) {
        return prepared;
    }
    const { job, settings, tokens } = prepared.data;
    try {
        const isBatch = job.prepared.request.batch === true;
        const push: PushOptions = {};
        if (!isBatch) {
            push.cost = { tokens };
        }
        if (options.signal !== undefined) {
            push.signal = options.signal;
        }
        const outcome = await (isBatch ? entry.batchQueue : entry.queue).push(job, push);
        return toResult(entry, outcome, job, settings);
    } catch (error) {
        return {
            ok: false,
            error: toCallError(entry, unexpectedError(error), settings, job.attempts),
        };
    }
}

/**
 * Validates `rawExtra` and `request`, applies defaults, prepares the request, merges extras, and estimates tokens.
 * @internal
 */
export function prepareModelJob(
    entry: ModelEntry,
    request: LlmRequest,
    rawExtra: unknown,
    options?: {
        validated?: boolean | undefined;
        workerDefaults?: LlmDefaults | undefined;
        workerExtra?: Record<string, unknown> | undefined;
        disableBatchDefault?: boolean | undefined;
    },
): Result<{ job: Job; settings: LlmSettings; tokens: number }, LlmError> {
    const names = namesOf(entry);
    let callExtra: Record<string, unknown>;
    try {
        if (!options?.validated) {
            if (rawExtra !== undefined && (!isPlainObject(rawExtra) || Object.hasOwn(rawExtra, '__proto__'))) {
                throw new TypeError('Invalid value for option "extra"');
            }
            validateRequest(request);
        }
        // copy before adapter check: a cyclic extra fails here as invalid request
        callExtra = copyPlain((rawExtra ?? {}) as Record<string, unknown>, 'extra');
        if (rawExtra !== undefined) {
            entry.adapter.validateExtra?.(callExtra, 'extra');
        }
    } catch (error) {
        return {
            ok: false,
            error: { code: 'invalid_request', message: errorMessage(error), retryable: false, ...names },
        };
    }

    try {
        const filled = applyDefaults(
            request,
            ...entry.defaults,
            ...(options?.workerDefaults === undefined ? [] : [options.workerDefaults]),
        );
        if (options?.disableBatchDefault && entry.capabilities.batch.default) {
            filled.batch = false;
        }
        const prepared = prepareRequest(filled, entry.model, entry.capabilities);
        if (!prepared.ok) {
            return { ok: false, error: { ...prepared.error, ...names } };
        }
        // copy layers so adapter mutations never reach stored extra; call extra is a fresh copy
        const layers = [
            ...copyPlain(entry.extras),
            ...(options?.workerExtra === undefined ? [] : [copyPlain(options.workerExtra)]),
            callExtra,
        ];
        const extra = entry.adapter.mergeExtra?.(layers) ?? mergeExtras(layers);
        const job: Job = { prepared: prepared.data, extra, attempts: 0 };
        const settings = toSettings(entry, prepared.data, extra);
        const tokens =
            prepared.data.request.batch === true ? 0 : estimateTokens(prepared.data.request, entry.charsPerToken);
        return { ok: true, data: { job, settings, tokens } };
    } catch (error) {
        return { ok: false, error: { ...unexpectedError(error), ...names } };
    }
}

/** Shallow-merges extra layers (later keys win); an `undefined` value keeps the earlier value. */
function mergeExtras(layers: Record<string, unknown>[]): Record<string, unknown> {
    const merged: Record<string, unknown> = {};
    for (const layer of layers) {
        for (const [key, value] of Object.entries(layer)) {
            if (value !== undefined) {
                merged[key] = value;
            }
        }
    }
    return merged;
}

/** Extracts applied settings from prepared request and merged extra options. */
function toSettings(entry: ModelEntry, prepared: PreparedRequest, extra: Record<string, unknown>): LlmSettings {
    const { request } = prepared;
    const settings: Record<string, unknown> = { name: entry.name, provider: entry.provider, model: request.model };
    // clone settings so caller mutations do not affect subsequent calls
    for (const field of SETTING_FIELDS) {
        if (request[field] !== undefined) {
            settings[field] = copyPlain(request[field]);
        }
    }
    if (prepared.json && entry.capabilities.json !== false) {
        settings.jsonMode = entry.capabilities.json;
    }
    if (request.tools !== undefined) {
        settings.tools = request.tools.map((tool) => tool.function.name);
    }
    if (Object.keys(extra).length > 0) {
        settings.extra = copyPlain(extra);
    }
    return settings as LlmSettings;
}

/** Creates model shortcut function bound to model entry; never throws or rejects. */
function createModelCall(entries: ReadonlyMap<string, ModelEntry>, entry: ModelEntry): LlmModelCall {
    return (input, options = {}) => {
        const call = toModelCall(input, options, entry.name);
        if (!call.ok) {
            const error = { ...call.error, name: entry.name, provider: entry.provider };
            return Promise.resolve({ ok: false, error });
        }
        return generate(entries, call.data.request, call.data.options);
    };
}

/**
 * Converts model shortcut arguments into request payload and call options.
 * @internal
 */
export function toModelCall(
    input: LlmModelInput,
    options: LlmModelOptions,
    name: string,
): Result<{ request: LlmRequest; options: LlmCallOptions }, LlmError> {
    try {
        if (!isPlainObject(options)) {
            throw new TypeError('Invalid value for the options: an object');
        }
        const { signal, extra, ...fields } = options;
        for (const key of ['model', 'messages']) {
            if (key in fields) {
                throw new TypeError(`Option "${key}" is not supported: llm.${name}() sets it from its name and input`);
            }
        }
        const callOptions: LlmCallOptions = {};
        if (signal !== undefined) {
            callOptions.signal = signal;
        }
        if (extra !== undefined) {
            callOptions.extra = extra;
        }
        const request = { ...fields, model: name, messages: toMessages(input) } as LlmRequest;
        return { ok: true, data: { request, options: callOptions } };
    } catch (error) {
        return { ok: false, error: { code: 'invalid_request', message: errorMessage(error), retryable: false } };
    }
}

/**
 * Normalizes model input into message array.
 * @throws {TypeError} If input is empty or invalid.
 */
function toMessages(input: LlmModelInput): LlmMessage[] {
    if (typeof input === 'string') {
        return [{ role: 'user', content: input }];
    }
    if (Array.isArray(input) && input.length > 0) {
        if (input.every((item) => isPlainObject(item) && 'role' in item)) {
            return [...(input as readonly LlmMessage[])];
        }
        if (input.every((item) => isPlainObject(item) && 'type' in item)) {
            return [{ role: 'user', content: [...(input as readonly LlmContentPart[])] }];
        }
    }
    throw new TypeError('Invalid value for the input: a string, content parts or messages');
}

/** Validates call options, resolves model entry, and checks request before job preparation. */
function checkCall(
    entries: ReadonlyMap<string, ModelEntry>,
    request: LlmRequest,
    options: LlmCallOptions,
): Result<{ entry: ModelEntry }, LlmError> {
    let entry: ModelEntry | undefined;
    try {
        // lookup early so errors carry model and provider names
        const model: unknown = isPlainObject(request) ? request.model : undefined;
        entry = typeof model === 'string' ? entries.get(model) : undefined;
        checkKeys(options, CALL_OPTION_KEYS, '');
        if (
            options.extra !== undefined &&
            (!isPlainObject(options.extra) || Object.hasOwn(options.extra, '__proto__'))
        ) {
            throw new TypeError('Invalid value for option "extra"');
        }
        if (options.signal !== undefined && !(options.signal instanceof AbortSignal)) {
            throw new TypeError('Invalid value for option "signal"');
        }
        validateRequest(request);
        if (entry === undefined) {
            throw new TypeError(`Invalid value for option "model": ${request.model} is not configured`);
        }
        return { ok: true, data: { entry } };
    } catch (error) {
        const invalid: LlmError = { code: 'invalid_request', message: errorMessage(error), retryable: false };
        return {
            ok: false,
            error: entry === undefined ? invalid : { ...invalid, name: entry.name, provider: entry.provider },
        };
    }
}

/**
 * **Executes embedding request**: splits input into batched provider calls via embedding queue.
 *
 * - books token estimates per batch, settled on reported input tokens
 * - fails fast on first failing call and aborts remaining batches (not on a release by a stopping queue)
 * - error preference: batch that ended the call (limiter error with job error as `cause`), then last provider
 *   error of other started batch, then limiter error of unstarted batch
 */
async function embed(
    entries: ReadonlyMap<string, ModelEntry>,
    request: LlmEmbedRequest,
    options: { signal?: AbortSignal },
): Promise<Result<LlmEmbedOutput, LlmError>> {
    const checked = checkEmbed(entries, request, options);
    if (!checked.ok) {
        return checked;
    }
    const { entry, inputs } = checked.data;
    const names = namesOf(entry);
    const startedAt = performance.now();
    const controller = new AbortController();
    const signal =
        options.signal === undefined ? controller.signal : AbortSignal.any([options.signal, controller.signal]);
    const { maxInputs } = entry.capabilities.embeddings;
    const jobs: EmbedJob[] = [];
    for (let start = 0; start < inputs.length; start += maxInputs) {
        const fields = {
            ...(request.task === undefined ? {} : { task: request.task }),
            ...(request.dimensions === undefined ? {} : { dimensions: request.dimensions }),
        };
        jobs.push({
            request: { model: entry.model, input: inputs.slice(start, start + maxInputs), ...fields },
            attempts: 0,
        });
    }
    // error of the batch that ended the call: its limiter error carries the job error (fatal, retries or wait exceeded)
    let triggered: AttemptError | undefined;
    // last provider error of a started batch that was released or aborted after another batch failed
    let failed: AttemptError | undefined;
    // limiter error of a batch that never made a provider call; only used when no started batch failed
    let unstarted: AttemptError | undefined;
    try {
        const outcomes = await Promise.all(
            jobs.map(async (job) => {
                const cost = { tokens: estimateEmbedTokens(job.request.input, entry.charsPerToken) };
                const outcome = await entry.embedQueue.push(job, { cost, signal });
                if (!outcome.ok) {
                    const { code, cause } = outcome.error;
                    // smart-limit sets the reason of the aborted push signal as cause
                    const isOwnAbort =
                        code === 'ABORTED' && controller.signal.aborted && cause === controller.signal.reason;
                    const error = fromLimiterError(outcome.error, job);
                    // an abort (own or caller) is never the trigger, also when an adapter reports it as job error
                    if (cause !== undefined && error.code !== 'aborted') {
                        triggered ??= error;
                    } else if (isOwnAbort && job.lastError !== undefined) {
                        failed ??= job.lastError;
                    } else if (
                        job.lastError === undefined &&
                        (isOwnAbort || code === 'MAX_WAIT_EXCEEDED' || code === 'STOPPED')
                    ) {
                        unstarted ??= error;
                    } else {
                        failed ??= error;
                    }
                    // released without cause: the queue is stopping and releases the other batches itself;
                    // aborting now would turn the outcome of the batch that stopped it into ABORTED
                    const isReleased = (code === 'MAX_WAIT_EXCEEDED' || code === 'STOPPED') && cause === undefined;
                    if (!isReleased) {
                        controller.abort();
                    }
                }
                return outcome;
            }),
        );
        const attempts = jobs.reduce((sum, job) => sum + job.attempts, 0);
        const chosen = triggered ?? failed ?? unstarted;
        if (chosen !== undefined) {
            const { output: _output, ...error } = chosen;
            return { ok: false, error: { ...error, ...names, attempts } };
        }
        const embeddings: number[][] = [];
        let inputTokens: number | null = null;
        let model = entry.model;
        for (const outcome of outcomes) {
            if (outcome.ok) {
                embeddings.push(...outcome.data.embeddings);
                model = outcome.data.model;
                inputTokens =
                    outcome.data.usage.inputTokens === null
                        ? inputTokens
                        : (inputTokens ?? 0) + outcome.data.usage.inputTokens;
            }
        }
        const ms = Math.round(performance.now() - startedAt);
        return {
            ok: true,
            data: { embeddings, ...names, model, usage: { inputTokens }, ms, calls: jobs.length, attempts },
        };
    } catch (error) {
        controller.abort();
        return { ok: false, error: { ...unexpectedError(error), ...names } };
    }
}

/** Validates embedding request parameters and checks model embedding capability. */
function checkEmbed(
    entries: ReadonlyMap<string, ModelEntry>,
    request: LlmEmbedRequest,
    options: { signal?: AbortSignal },
): Result<{ entry: ModelEntry; inputs: { text: string; title?: string }[] }, LlmError> {
    let entry: ModelEntry | undefined;
    try {
        const model: unknown = isPlainObject(request) ? request.model : undefined;
        entry = typeof model === 'string' ? entries.get(model) : undefined;
        checkKeys(options, EMBED_OPTION_KEYS, '');
        if (options.signal !== undefined && !(options.signal instanceof AbortSignal)) {
            throw new TypeError('Invalid value for option "signal"');
        }
        if (!isPlainObject(request)) {
            throw new TypeError('Invalid value for option "request"');
        }
        checkKeys(request, EMBED_KEYS, '');
        if (typeof request.model !== 'string' || request.model === '') {
            throw new TypeError('Invalid value for option "model"');
        }
        if (entry === undefined) {
            throw new TypeError(`Invalid value for option "model": ${request.model} is not configured`);
        }
        const { inputs } = validateEmbedRequestFields(request.input, request.task, request.dimensions, false);
        if (!entry.capabilities.embeddings.supported) {
            const message = `${entry.name} does not support embeddings`;
            return { ok: false, error: { code: 'unsupported', message, retryable: false, ...namesOf(entry) } };
        }
        return { ok: true, data: { entry, inputs } };
    } catch (error) {
        const invalid: LlmError = { code: 'invalid_request', message: errorMessage(error), retryable: false };
        return { ok: false, error: entry === undefined ? invalid : { ...invalid, ...namesOf(entry) } };
    }
}

/**
 * Validates and normalizes embedding `input`, `task`, and `dimensions` fields.
 * @throws {TypeError} If any field is invalid.
 * @internal
 */
export function validateEmbedRequestFields(
    rawInput: unknown,
    task: unknown,
    dimensions: unknown,
    allowSingleObject: boolean,
): { inputs: { text: string; title?: string }[]; fields: { task?: LlmEmbedTask; dimensions?: number } } {
    const given: unknown =
        typeof rawInput === 'string' || (allowSingleObject && isPlainObject(rawInput)) ? [rawInput] : rawInput;
    if (!Array.isArray(given) || given.length === 0) {
        throw new TypeError('Invalid value for option "input": one or more texts');
    }
    const inputs = given.map((input: LlmEmbedInput, index) => toEmbedText(input, `input.${index}`));
    if (task !== undefined && !EMBED_TASKS.has(task)) {
        throw new TypeError(
            'Invalid value for option "task": query, document, similarity, classification or clustering',
        );
    }
    if (task !== 'document' && inputs.some((input) => input.title !== undefined)) {
        throw new TypeError('Option "input.title" is not supported: only with task document');
    }
    if (dimensions !== undefined && !(Number.isInteger(dimensions) && (dimensions as number) > 0)) {
        throw new TypeError('Invalid value for option "dimensions": a positive integer');
    }
    const fields = {
        ...(task === undefined ? {} : { task: task as LlmEmbedTask }),
        ...(dimensions === undefined ? {} : { dimensions: dimensions as number }),
    };
    return { inputs, fields };
}

/**
 * Estimates embedding token count from input text and title lengths.
 * @internal
 */
export function estimateEmbedTokens(
    inputs: readonly { text: string; title?: string }[],
    charsPerToken: number,
): number {
    const characters = inputs.reduce((sum, input) => sum + input.text.length + (input.title?.length ?? 0), 0);
    return Math.ceil(characters / charsPerToken);
}

/**
 * Normalizes embedding input text and optional title.
 * @throws {TypeError} If input text or title is invalid.
 */
function toEmbedText(input: LlmEmbedInput, option: string): { text: string; title?: string } {
    if (typeof input === 'string') {
        if (input === '') {
            throw new TypeError(`Invalid value for option "${option}": a non-empty text`);
        }
        return { text: input };
    }
    checkKeys(input, EMBED_INPUT_KEYS, `${option}.`);
    if (typeof input.text !== 'string' || input.text === '') {
        throw new TypeError(`Invalid value for option "${option}.text": a non-empty text`);
    }
    if (input.title !== undefined && (typeof input.title !== 'string' || input.title === '')) {
        throw new TypeError(`Invalid value for option "${option}.title": a non-empty text`);
    }
    return input.title === undefined ? { text: input.text } : { text: input.text, title: input.title };
}

/**
 * Returns model and provider name object from model entry.
 * @internal
 */
export function namesOf(entry: ModelEntry): { name: string; provider: string } {
    return { name: entry.name, provider: entry.provider };
}

/**
 * Executes single embedding attempt and settles token bucket usage.
 * @internal
 */
export async function attemptEmbed(
    adapter: LlmProvider,
    job: EmbedJob,
    signal: AbortSignal,
): Promise<JobResult<LlmProviderEmbedOutput>> {
    job.attempts += 1;
    try {
        const result = await (adapter.embed as NonNullable<LlmProvider['embed']>)(job.request, { signal });
        checkResult(result, isEmbedOutput, adapter.name);
        if (!result.ok) {
            job.lastError = result.error;
            return toJobError(result.error);
        }
        const count = result.data.embeddings.length;
        if (count !== job.request.input.length) {
            const message = `${adapter.name} returned ${count} vectors for ${job.request.input.length} texts`;
            job.lastError = { code: 'unexpected', message, retryable: false };
            return toJobError(job.lastError);
        }
        const tokens = result.data.usage.inputTokens;
        return tokens === null ? { ok: true, data: result.data } : { ok: true, data: result.data, usage: { tokens } };
    } catch (error) {
        job.lastError = unexpectedError(error);
        return toJobError(job.lastError);
    }
}

/** Lists models supported by provider adapter; never throws or rejects. */
async function listModels(
    adapters: ReadonlyMap<string, LlmProvider>,
    provider: string,
    options: { signal?: AbortSignal },
): Promise<Result<LlmModelInfo[], LlmError>> {
    try {
        checkKeys(options, LIST_OPTION_KEYS, '');
        if (options.signal !== undefined && !(options.signal instanceof AbortSignal)) {
            throw new TypeError('Invalid value for option "signal"');
        }
    } catch (error) {
        return { ok: false, error: { code: 'invalid_request', message: errorMessage(error), retryable: false } };
    }
    const adapter = adapters.get(provider);
    if (adapter === undefined) {
        const message = `Invalid value for option "provider": ${provider} is not configured`;
        return { ok: false, error: { code: 'invalid_request', message, retryable: false } };
    }
    if (adapter.listModels === undefined) {
        return {
            ok: false,
            error: { code: 'unsupported', message: `${adapter.name} cannot list models`, retryable: false },
        };
    }
    try {
        return await adapter.listModels(options);
    } catch (error) {
        return { ok: false, error: unexpectedError(error) };
    }
}

/**
 * Validates extra provider options object.
 * @throws {TypeError} If extra is not plain object, contains __proto__, or fails adapter check.
 * @internal
 */
export function validateExtra(adapter: LlmProvider, extra: unknown, option: string): void {
    if (extra === undefined) {
        return;
    }
    if (!isPlainObject(extra) || Object.hasOwn(extra, '__proto__')) {
        throw new TypeError(`Invalid value for option "${option}"`);
    }
    adapter.validateExtra?.(extra, option);
}

/**
 * **Executes single provider attempt**: calls provider adapter and validates answer JSON.
 *
 * - normal call: 429, timeout or outage locks model queue; reported usage settles token buckets
 * - batch call: retries retryable errors with backoff without locking queue
 * @internal
 */
export async function attempt(
    adapter: LlmProvider,
    job: Job,
    signal: AbortSignal,
    isBatch: boolean,
): Promise<JobResult<Answer>> {
    job.attempts += 1;
    try {
        const result = await adapter.generate(job.prepared.request, { signal, extra: job.extra });
        checkResult(result, isProviderOutput, adapter.name);
        if (isBatch) {
            const checked = result.ok ? checkAnswer(job.prepared, result.data) : result;
            if (checked.ok) {
                return { ok: true, data: checked.data };
            }
            const { error } = checked;
            job.lastError = error;
            const type: JobErrorType = error.retryable ? 'retry_backoff' : 'fatal';
            const jobError: JobError = { type, message: error.message, code: error.code, cause: error };
            if (error.retryAfterMs !== undefined) {
                jobError.retryAfterMs = error.retryAfterMs;
            }
            return { ok: false, error: jobError };
        }
        if (!result.ok) {
            job.lastError = result.error;
            return toJobError(result.error);
        }
        const checked = checkAnswer(job.prepared, result.data);
        if (!checked.ok) {
            job.lastError = checked.error;
            return toJobError(checked.error);
        }
        const tokens = usedTokens(result.data.usage);
        return tokens === undefined
            ? { ok: true, data: checked.data }
            : { ok: true, data: checked.data, usage: { tokens } };
    } catch (error) {
        return toJobError(unexpectedError(error));
    }
}

/** Parses and validates answer text against expected JSON schema, or as JSON object without schema. */
function checkAnswer(prepared: PreparedRequest, output: LlmProviderOutput): Result<Answer, AttemptError> {
    if (!prepared.json || (output.toolCalls?.length ?? 0) > 0) {
        return { ok: true, data: output };
    }
    const parsed = parseJsonText(output.text);
    const answered = { text: output.text, model: output.model, usage: output.usage, ms: output.ms };
    if (parsed === undefined) {
        return {
            ok: false,
            error: {
                code: 'invalid_json',
                message: 'The answer is not JSON',
                retryable: false,
                ...answered,
                output,
            },
        };
    }
    const normalized =
        prepared.strict && prepared.schema !== undefined
            ? removeOptionalNulls(parsed.value, prepared.schema)
            : parsed.value;
    const json =
        prepared.request.response_format?.type === 'json_object'
            ? stripJsonObjectEcho(normalized, prepared.schema)
            : normalized;
    const mismatch = prepared.schema === undefined ? undefined : findSchemaMismatch(json, prepared.schema);
    if (mismatch !== undefined || (prepared.schema === undefined && !isPlainObject(json))) {
        return {
            ok: false,
            error: {
                code: 'invalid_json',
                message:
                    mismatch === undefined
                        ? 'The answer is not a JSON object'
                        : `The answer does not match the schema: ${mismatch}`,
                retryable: false,
                ...answered,
                output: { ...output, json },
            },
        };
    }
    return { ok: true, data: { ...output, json } };
}

/** Maps attempt error to smart-limit job error with retry and usage policy. */
function toJobError(error: AttemptError): { ok: false; error: JobError } {
    const jobError: JobError = { type: jobErrorType(error), message: error.message, code: error.code, cause: error };
    if (error.retryAfterMs !== undefined) {
        jobError.retryAfterMs = error.retryAfterMs;
    }
    const tokens = error.usage === undefined ? undefined : usedTokens(error.usage);
    if (tokens !== undefined) {
        jobError.usage = { tokens };
    } else if (error.code === 'rate_limited') {
        // refund token estimate on rate limit rejection
        jobError.usage = { tokens: 0 };
    }
    return { ok: false, error: jobError };
}

/**
 * **Maps error to queue retry type**: outages lock queue, request errors retry alone.
 *
 * - `backoff_global` (single probe, no `maxRetries` used, bounded by `maxWaitMs`): retryable 429, 5xx, network,
 *   attempt timeout
 * - `retry_backoff`: other retryable errors (e.g. 408, 409, 425)
 * - `fatal`: non-retryable errors
 */
function jobErrorType(error: AttemptError): JobErrorType {
    if (!error.retryable) {
        return 'fatal';
    }
    const isServerError = error.code === 'http' && (error.status ?? 0) >= MIN_SERVER_ERROR_STATUS;
    return GLOBAL_ERROR_CODES.has(error.code) || isServerError ? 'backoff_global' : 'retry_backoff';
}

/** Creates result object from job outcome with settings and attempt count. */
function toResult(
    entry: ModelEntry,
    outcome: JobOutcome<Answer>,
    job: Job,
    settings: LlmSettings,
): Result<LlmOutput, LlmError> {
    if (outcome.ok) {
        const names = { name: entry.name, provider: entry.provider };
        return { ok: true, data: { ...outcome.data, ...names, settings, attempts: job.attempts } };
    }
    return { ok: false, error: toCallError(entry, fromLimiterError(outcome.error, job), settings, job.attempts) };
}

/**
 * Enriches error with model metadata, applied settings, and attempt count.
 * @internal
 */
export function toCallError(entry: ModelEntry, error: AttemptError, settings: LlmSettings, attempts: number): LlmError {
    const names = { name: entry.name, provider: entry.provider };
    const { output, ...rest } = error;
    return {
        ...rest,
        ...names,
        ...(output === undefined ? {} : { output: { ...output, ...names } }),
        settings,
        attempts,
    };
}

/**
 * **Maps smart-limit limiter error to attempt error.**
 *
 * - halt (`MAX_WAIT_EXCEEDED`, `STOPPED`): same `limiter` error for every call, probe included; call's last provider
 *   error as `cause` and in `message`
 * - failure (`RETRIES_EXHAUSTED`, `FATAL`): last provider error
 * @internal
 */
export function fromLimiterError(error: LimiterError, job: { lastError?: AttemptError }): AttemptError {
    if (error.code === 'ABORTED') {
        return { code: 'aborted', message: 'Aborted', retryable: false };
    }
    if (HALT_CODES.has(error.code)) {
        return haltError(error, job.lastError);
    }
    const cause = error.cause as { cause?: unknown } | undefined;
    const last = cause?.cause as AttemptError | undefined;
    if (last !== undefined && typeof last === 'object' && 'code' in last && 'retryable' in last) {
        return last;
    }
    if (error.code === 'TIMEOUT') {
        return { code: 'timeout', message: error.message, retryable: true };
    }
    return { code: 'limiter', message: error.message, retryable: false, limiterCode: error.code };
}

/** Creates `limiter` error of halted queue; call's last provider error as `cause` and in `message`. */
function haltError(error: LimiterError, last: AttemptError | undefined): AttemptError {
    const halt: AttemptError = { code: 'limiter', message: error.message, retryable: false, limiterCode: error.code };
    if (last === undefined) {
        return halt;
    }
    const { output: _output, cause: _cause, ...cause } = last;
    return { ...halt, message: `${error.message} Last error (${last.code}): ${last.message}`, cause };
}

/** Creates unexpected error from thrown exception. */
function unexpectedError(error: unknown): LlmError {
    return { code: 'unexpected', message: errorMessage(error), retryable: false };
}

/**
 * Extracts error message string from unknown error.
 * @internal
 */
export function errorMessage(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}

/**
 * **Checks adapter result shape**: lenient guard so malformed results map to `unexpected`.
 *
 * - success: plain `data` accepted by `isData`
 * - failure: plain `error` with string `code`/`message` and boolean `retryable`
 * - `usage` (also optional error `usage`): each token field finite non-negative number or `null`
 * @throws {Error} If result is malformed.
 */
function checkResult(result: unknown, isData: (data: Record<string, unknown>) => boolean, name: string): void {
    const valid =
        isPlainObject(result) &&
        (result.ok === true
            ? isPlainObject(result.data) && isData(result.data)
            : result.ok === false &&
              isPlainObject(result.error) &&
              typeof result.error.code === 'string' &&
              typeof result.error.message === 'string' &&
              typeof result.error.retryable === 'boolean' &&
              (result.error.usage === undefined || isUsage(result.error.usage, USAGE_KEYS)));
    if (!valid) {
        throw new Error(`${name} returned a malformed result`);
    }
}

/** Checks generation output fields core reads; `text` may be empty, optional fields are not checked. */
function isProviderOutput(data: Record<string, unknown>): boolean {
    return (
        typeof data.text === 'string' &&
        typeof data.model === 'string' &&
        isUsage(data.usage, USAGE_KEYS) &&
        typeof data.ms === 'number'
    );
}

/** Checks embedding output fields core reads. */
function isEmbedOutput(data: Record<string, unknown>): boolean {
    return (
        Array.isArray(data.embeddings) &&
        typeof data.model === 'string' &&
        isUsage(data.usage, EMBED_USAGE_KEYS) &&
        typeof data.ms === 'number'
    );
}

/** Checks usage object: each of `keys` finite non-negative number or `null`. */
function isUsage(usage: unknown, keys: readonly string[]): boolean {
    return (
        isPlainObject(usage) &&
        keys.every((key) => {
            const count = usage[key];
            return count === null || (typeof count === 'number' && Number.isFinite(count) && count >= 0);
        })
    );
}

/** Checks whether value is undefined or a function. */
function isOptionalFunction(value: unknown): boolean {
    return value === undefined || typeof value === 'function';
}

/** Sums input, output, and reasoning tokens from usage report. */
function usedTokens(usage: LlmOutput['usage']): number | undefined {
    if (usage.inputTokens === null && usage.outputTokens === null && usage.reasoningTokens === null) {
        return undefined;
    }
    return (usage.inputTokens ?? 0) + (usage.outputTokens ?? 0) + (usage.reasoningTokens ?? 0);
}
