// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

// Single config with Gemini, DeepSeek, Groq, and local Ollama; sends the same request to each.
// Run: bun examples/hot-swap.ts (env GEMINI_API_KEY, DEEPSEEK_API_KEY, GROQ_API_KEY; Ollama on localhost)

import { fileURLToPath } from 'node:url';
import { createLlm, imageFromFile, type LlmResponseFormat } from '@smart-llm/core';
import { createDeepseekProvider, DEEPSEEK_API_KEY_ENV } from '@smart-llm/deepseek';
import { createGeminiProvider, GEMINI_API_KEY_ENV } from '@smart-llm/gemini';
import { createGroqProvider, GROQ_API_KEY_ENV } from '@smart-llm/groq';
import { createOllamaProvider } from '@smart-llm/ollama';

// -------------------------------------------------------------------
// --- 1. Constants
// -------------------------------------------------------------------

/** Missing API key env vars (provider factories throw without them). */
const missingKeys = [GEMINI_API_KEY_ENV, DEEPSEEK_API_KEY_ENV, GROQ_API_KEY_ENV].filter((name) => !process.env[name]);
if (missingKeys.length > 0) {
    console.error(`Missing env variables: ${missingKeys.join(', ')}`);
    process.exit(1);
}

/** Multi-provider LLM with Gemini, DeepSeek, Groq, and Ollama. */
const llm = createLlm({
    // Base defaults across all providers and models
    defaults: { temperature: 0.2, max_tokens: 2000 },
    // Global retry and wait limits
    limiterOptions: { maxRetries: 2, maxWaitMs: 120_000 },
    providers: {
        gemini: {
            adapter: createGeminiProvider(),
            models: {
                // Model capabilities (unlisted stay unsupported) and per-model rate limits
                flash: {
                    model: 'gemini-3.8-flash',
                    capabilities: { images: true, json: true, reasoning: { supported: true } },
                    modelLimits: { rpm: 1000, tpm: 1_000_000 },
                },
                // Alias with high default reasoning effort
                'flash-think': {
                    model: 'gemini-3.8-flash',
                    capabilities: { images: true, json: true, reasoning: { supported: true, default: 'high' } },
                    modelLimits: { rpm: 1000 },
                },
            },
        },
        deepseek: {
            adapter: createDeepseekProvider(),
            // Account-wide concurrency limit shared across DeepSeek models
            sharedLimits: { concurrency: 10 },
            models: {
                'ds-flash': {
                    model: 'deepseek-flash',
                    capabilities: {
                        images: true,
                        tools: true,
                        json: true,
                        reasoning: { supported: true, default: 'none' },
                    },
                },
            },
        },
        groq: {
            adapter: createGroqProvider(),
            models: {
                'gpt-oss': {
                    model: 'openai/gpt-oss-120b',
                    // Fixed reasoning levels map requested effort to nearest supported level
                    capabilities: {
                        tools: true,
                        json: true,
                        reasoning: { supported: true, levels: ['low', 'medium', 'high'] },
                    },
                    // Free-tier rate limits with minimum request interval
                    modelLimits: { rpm: 30, tpm: 8000, rpd: 1000, intervalMs: 3000 },
                },
            },
        },
        ollama: {
            adapter: createOllamaProvider(),
            // Local server single-concurrency limit
            sharedLimits: { concurrency: 1 },
            charsPerToken: 3.5,
            // Or inspect server models dynamically via fetchOllamaCapabilities()
            models: { qwen: { model: 'qwen2.5:7b', capabilities: { tools: true, json: true } } },
        },
    },
});

/** JSON schema for word classification. */
const word: LlmResponseFormat = {
    type: 'json_schema',
    json_schema: {
        name: 'word',
        schema: {
            type: 'object',
            properties: {
                kind: { type: 'string', enum: ['noun', 'verb', 'adjective'], description: 'Word class' },
                plural: { type: 'string', description: 'Plural form, only for nouns' },
            },
            required: ['kind'],
        },
    },
};

// -------------------------------------------------------------------
// --- 2. Private Functions
// -------------------------------------------------------------------

/** Sends uniform requests across all configured providers. */
async function main(): Promise<void> {
    for (const model of ['flash', 'ds-flash', 'gpt-oss', 'qwen'] as const) {
        const result = await llm.generate({
            model,
            messages: [{ role: 'user', content: 'Classify the word "house".' }],
            response_format: word,
        });
        console.log(model, result.ok ? result.data.json : result.error);
    }

    // Unsupported capabilities fail before sending a request
    const photo = await imageFromFile(
        fileURLToPath(new URL('../packages/core/tests/fixtures/word-pelican.png', import.meta.url)),
    );
    for (const model of ['flash', 'qwen'] as const) {
        const result = await llm.generate({
            model,
            messages: [{ role: 'user', content: [{ type: 'text', text: 'What is in the picture?' }, photo] }],
        });
        console.log(model, result.ok ? result.data.text : result.error.code);
    }

    // Model shorthand: llm.<modelName>(prompt, options)
    const short = await llm.flash('Say hi in one word.', { temperature: 0 });
    console.log('flash', short.ok ? short.data.text : short.error);
}

if (import.meta.main) {
    await main();
}
