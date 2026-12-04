import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import cors from '@fastify/cors';
import multipart from '@fastify/multipart';
import fastifyStatic from '@fastify/static';
import swagger from '@fastify/swagger';
import swaggerUi from '@fastify/swagger-ui';
import Fastify, { type FastifyInstance } from 'fastify';
import { z } from 'zod';
import {
  CHUNKING_STRATEGY_CATALOG,
  DomainProfileSchema,
  EMBEDDING_PROVIDER_CATALOG,
  EmbeddingProviderIdSchema,
  EvalRunRequestSchema,
  LLM_PROVIDER_CATALOG,
  LLMProviderIdSchema,
  QueryRequestSchema,
  RETRIEVAL_MODE_CATALOG,
  RuntimePipelineConfigSchema,
  VECTOR_STORE_CATALOG,
  type RuntimePipelineConfig,
} from '@nexus-rag/shared';
import { EvalService } from '../../application/eval.service.js';
import { IngestService } from '../../application/ingest.service.js';
import { syncWorkspacesFromPinecone } from '../../application/pinecone-sync.js';
import { QueryService } from '../../application/query.service.js';
import { BUILT_IN_SAMPLES } from '../../application/sample-datasets.js';
import { buildDefaultPipelineConfig, resolveEffectiveConfig, type AppEnv } from '../../config/env.js';
import type { CachePort } from '../../domain/ports/cache.port.js';
import type { MetadataStorePort } from '../../domain/ports/metadata-store.port.js';
import { InMemoryLRUCache } from '../../infrastructure/cache/in-memory-cache.js';
import { ChunkerRegistry } from '../../infrastructure/chunkers/chunker-registry.js';
import { EmbeddingProviderRegistry } from '../../infrastructure/embeddings/embedding-registry.js';
import { LLMProviderRegistry } from '../../infrastructure/llm/llm-registry.js';
import {
  discoverEmbeddingModels,
  discoverLlmModels,
  pickBestAvailableModel,
} from '../../infrastructure/llm/model-discovery.js';
import { JsonMetadataStore } from '../../infrastructure/metadata/json-metadata-store.js';
import { ParserRegistry } from '../../infrastructure/parsers/parser-registry.js';
import {
  createPineconeServerlessIndex,
  listPineconeIndexes,
  type PineconeIndexSummary,
} from '../../infrastructure/vectorstores/pinecone-store.js';
import { VectorStoreRegistry } from '../../infrastructure/vectorstores/vector-store-registry.js';
import {
  createSessionToken,
  isPasscodeAuthEnabled,
  LoginAttemptLimiter,
  parseCookie,
  serializeSessionCookie,
  SESSION_COOKIE_NAME,
  verifyPasscodeMatch,
  verifySessionToken,
} from './passcode-auth.js';

export interface AppServices {
  env: AppEnv;
  cache: CachePort;
  metadata: MetadataStorePort;
  llms: LLMProviderRegistry;
  embeddings: EmbeddingProviderRegistry;
  vectorStores: VectorStoreRegistry;
  parsers: ParserRegistry;
  chunkers: ChunkerRegistry;
  ingestService: IngestService;
  queryService: QueryService;
  evalService: EvalService;
}

export function createDefaultServices(env: AppEnv): AppServices {
  const dataDir = path.resolve(env.DATA_DIR);
  const cache = new InMemoryLRUCache(env.CACHE_MAX_ENTRIES);
  const metadata = new JsonMetadataStore(dataDir);
  const llms = new LLMProviderRegistry();
  const embeddings = new EmbeddingProviderRegistry();
  const vectorStores = new VectorStoreRegistry(dataDir);
  const parsers = new ParserRegistry();
  const chunkers = new ChunkerRegistry();

  const ingestService = new IngestService(
    parsers,
    chunkers,
    embeddings,
    vectorStores,
    metadata,
    cache
  );
  const queryService = new QueryService(llms, embeddings, vectorStores, metadata, cache);
  const evalService = new EvalService(queryService);

  return {
    env,
    cache,
    metadata,
    llms,
    embeddings,
    vectorStores,
    parsers,
    chunkers,
    ingestService,
    queryService,
    evalService,
  };
}

export async function buildApp(services: AppServices): Promise<FastifyInstance> {
  const { env } = services;
  const app = Fastify({
    logger:
      env.NODE_ENV === 'test'
        ? false
        : {
            level: env.LOG_LEVEL,
            redact: [
              'req.headers.authorization',
              'req.headers.cookie',
              'req.body.passcode',
              'req.body.apiKey',
              'req.body.pineconeApiKey',
              'req.body.config.llm.apiKey',
              'req.body.config.embedding.apiKey',
              'req.body.config.vectorStore.pineconeApiKey',
            ],
          },
  });

  const allowedOrigins = env.CORS_ORIGINS.split(',')
    .map((s) => s.trim())
    .filter(Boolean);

  await app.register(cors, {
    origin: allowedOrigins.includes('*') ? true : allowedOrigins,
    methods: ['GET', 'POST', 'PATCH', 'DELETE', 'OPTIONS'],
    credentials: true,
  });

  await app.register(multipart, {
    limits: { fileSize: 15 * 1024 * 1024 },
  });

  await app.register(swagger, {
    openapi: {
      info: {
        title: 'Nexus RAG API',
        description:
          'Plug-and-play, provider-agnostic conversational RAG workbench with hybrid retrieval, guardrails, observability, and built-in evals.',
        version: '1.0.0',
      },
    },
  });

  await app.register(swaggerUi, {
    routePrefix: '/docs',
  });

  // Automatically recover workspaces & document metadata from Pinecone when ephemeral local storage resets
  const startupSyncPromise = (async () => {
    if (env.NODE_ENV === 'test' || !env.PINECONE_API_KEY?.trim()) return;
    try {
      const existing = await services.metadata.listWorkspaces();
      const totalDocs = existing.reduce((sum, w) => sum + w.documentCount, 0);
      if (totalDocs > 0) return;

      const indexes = await listPineconeIndexes(env.PINECONE_API_KEY).catch(() => []);
      const targets = new Map<string, string | undefined>();
      for (const idx of indexes) {
        targets.set(idx.name, idx.host);
      }
      if (env.PINECONE_INDEX_NAME?.trim() && !targets.has(env.PINECONE_INDEX_NAME.trim())) {
        targets.set(env.PINECONE_INDEX_NAME.trim(), env.PINECONE_HOST || undefined);
      }
      for (const [indexName, host] of targets.entries()) {
        await syncWorkspacesFromPinecone({
          vectorStores: services.vectorStores,
          metadata: services.metadata,
          vectorStoreConfig: {
            provider: 'pinecone',
            pineconeApiKey: env.PINECONE_API_KEY,
            pineconeIndexName: indexName,
            pineconeHost: host,
          },
        }).catch(() => undefined);
      }
    } catch {
      // Never block server boot if Pinecone cloud lookup fails temporarily
    }
  })();

  // HTTP security headers (XSS, MIME-sniffing, clickjacking protection)
  app.addHook('onSend', async (req, reply, payload) => {
    reply.header('X-Content-Type-Options', 'nosniff');
    reply.header('X-Frame-Options', 'DENY');
    reply.header('Referrer-Policy', 'no-referrer');
    reply.header('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
    if (!req.url.startsWith('/docs')) {
      reply.header(
        'Content-Security-Policy',
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'"
      );
    }
    return payload;
  });

  app.get('/api/health', async () => ({
    status: 'ok',
    uptimeSeconds: Math.round(process.uptime()),
    cache: services.cache.stats(),
    timestamp: new Date().toISOString(),
  }));

  // --- Optional Passcode Access Gate ---
  const loginLimiter = new LoginAttemptLimiter();

  app.addHook('onRequest', async (req, reply) => {
    if (!isPasscodeAuthEnabled(env) || req.method === 'OPTIONS') return;
    const pathname = req.url.split('?')[0] ?? '/';
    const isProtected = pathname.startsWith('/api') || pathname.startsWith('/docs');
    if (!isProtected) return;

    if (
      pathname === '/api/health' ||
      pathname === '/api/auth/status' ||
      pathname === '/api/auth/login' ||
      pathname === '/api/auth/logout'
    ) {
      return;
    }

    const token = parseCookie(req.headers.cookie, SESSION_COOKIE_NAME);
    if (!verifySessionToken(token, env)) {
      return reply.code(401).send({
        error: 'Authentication required. Enter the access passcode.',
      });
    }
  });

  app.get('/api/auth/status', async (req) => {
    const enabled = isPasscodeAuthEnabled(env);
    if (!enabled) {
      return { enabled: false, authenticated: true };
    }
    const token = parseCookie(req.headers.cookie, SESSION_COOKIE_NAME);
    return {
      enabled: true,
      authenticated: verifySessionToken(token, env),
    };
  });

  app.post('/api/auth/login', async (req, reply) => {
    if (!isPasscodeAuthEnabled(env)) {
      return { authenticated: true };
    }
    const clientIp = req.ip || 'unknown';
    if (loginLimiter.isBlocked(clientIp)) {
      return reply.code(429).send({
        error: 'Too many failed passcode attempts. Please wait 15 minutes and try again.',
      });
    }
    const parsed = z.object({ passcode: z.string().min(1).max(200) }).safeParse(req.body ?? {});
    if (!parsed.success) {
      return reply.code(400).send({ error: 'Access passcode is required.' });
    }
    if (!verifyPasscodeMatch(parsed.data.passcode.trim(), env.ACCESS_PASSCODE!.trim())) {
      loginLimiter.recordFailure(clientIp);
      return reply.code(401).send({ error: 'Invalid access passcode.' });
    }

    loginLimiter.clear(clientIp);
    const token = createSessionToken(env);
    const forwardedProto = req.headers['x-forwarded-proto'];
    const isHttps =
      req.protocol === 'https' ||
      (typeof forwardedProto === 'string' && forwardedProto.split(',')[0]?.trim() === 'https');
    reply.header('Set-Cookie', serializeSessionCookie(token, 7 * 24 * 60 * 60, isHttps));
    return { authenticated: true };
  });

  app.post('/api/auth/logout', async (req, reply) => {
    const forwardedProto = req.headers['x-forwarded-proto'];
    const isHttps =
      req.protocol === 'https' ||
      (typeof forwardedProto === 'string' && forwardedProto.split(',')[0]?.trim() === 'https');
    reply.header('Set-Cookie', serializeSessionCookie('', 0, isHttps));
    return { authenticated: false };
  });

  app.get('/api/catalog', async () => {
    const defaultConfig = buildDefaultPipelineConfig(env);
    let llmProviders = LLM_PROVIDER_CATALOG.map((p) => ({
      ...p,
      suggestedModels: [...p.suggestedModels],
    }));
    let embeddingProviders = EMBEDDING_PROVIDER_CATALOG.map((p) => ({
      ...p,
      suggestedModels: [...p.suggestedModels],
    }));
    let pineconeIndexes: PineconeIndexSummary[] = [];

    if (env.NODE_ENV !== 'test') {
      const cacheKey = 'catalog:live-models:v2';
      let discovered = await services.cache.get<{
        groq: string[];
        gemini: string[];
        geminiEmb: string[];
        openai: string[];
        pinecone: PineconeIndexSummary[];
      }>(cacheKey);

      if (!discovered) {
        const [groq, gemini, geminiEmb, openai, pinecone] = await Promise.all([
          discoverLlmModels('groq', env.GROQ_API_KEY, env.GROQ_BASE_URL),
          discoverLlmModels('gemini', env.GEMINI_API_KEY, env.GEMINI_BASE_URL),
          discoverEmbeddingModels('gemini', env.GEMINI_API_KEY, env.GEMINI_BASE_URL),
          discoverLlmModels('openai-compat', env.OPENAI_API_KEY, env.OPENAI_BASE_URL),
          env.PINECONE_API_KEY?.trim()
            ? listPineconeIndexes(env.PINECONE_API_KEY).catch(() => [])
            : Promise.resolve([]),
        ]);
        discovered = { groq, gemini, geminiEmb, openai, pinecone };
        await services.cache.set(cacheKey, discovered, 300);
      }
      pineconeIndexes = discovered.pinecone;

      llmProviders = llmProviders.map((p) => {
        if (p.id === 'groq' && discovered.groq.length > 0) {
          return { ...p, suggestedModels: discovered.groq };
        }
        if (p.id === 'gemini' && discovered.gemini.length > 0) {
          return { ...p, suggestedModels: discovered.gemini };
        }
        if (p.id === 'openai-compat' && discovered.openai.length > 0) {
          return { ...p, suggestedModels: discovered.openai };
        }
        return p;
      });

      embeddingProviders = embeddingProviders.map((p) => {
        if (p.id === 'gemini' && discovered.geminiEmb.length > 0) {
          return { ...p, suggestedModels: discovered.geminiEmb };
        }
        return p;
      });

      // Ensure default LLM provider & model are actually accessible by the configured server key
      if (defaultConfig.llm.provider === 'groq' && discovered.groq.length === 0 && discovered.gemini.length > 0) {
        defaultConfig.llm.provider = 'gemini';
        defaultConfig.llm.model = 'gemini-3.5-flash-lite';
      }

      const defaultPreset = llmProviders.find((p) => p.id === defaultConfig.llm.provider);
      if (defaultPreset && defaultPreset.suggestedModels.length > 0) {
        defaultConfig.llm.model = pickBestAvailableModel(
          defaultConfig.llm.provider,
          defaultPreset.suggestedModels,
          defaultConfig.llm.model
        );
      }

      if (defaultConfig.embedding.provider === 'gemini') {
        if (discovered.geminiEmb.length > 0) {
          defaultConfig.embedding.model = discovered.geminiEmb.includes('gemini-embedding-001')
            ? 'gemini-embedding-001'
            : discovered.geminiEmb[0]!;
        } else {
          defaultConfig.embedding.provider = 'local-sparse';
          defaultConfig.embedding.model = 'local-hash-tfidf-512';
        }
      }
      if (discovered.pinecone.length > 0) {
        const standardIndexes = discovered.pinecone.filter((i) => !i.hasSchema);
        const pool = standardIndexes.length > 0 ? standardIndexes : discovered.pinecone;
        const currentIdx = pool.find(
          (i) => i.name === defaultConfig.vectorStore.pineconeIndexName
        );
        const chosen = currentIdx ?? pool[0]!;
        defaultConfig.vectorStore.pineconeIndexName = chosen.name;
        defaultConfig.vectorStore.pineconeHost = chosen.host;
      }
    }

    return {
      llmProviders,
      embeddingProviders,
      vectorStores: VECTOR_STORE_CATALOG,
      chunkingStrategies: CHUNKING_STRATEGY_CATALOG,
      retrievalModes: RETRIEVAL_MODE_CATALOG,
      pineconeIndexes,
      defaultConfig,
      serverKeyAvailability: {
        groq: Boolean(env.GROQ_API_KEY?.trim()),
        gemini: Boolean(env.GEMINI_API_KEY?.trim()),
        openai: Boolean(env.OPENAI_API_KEY?.trim()),
        anthropic: Boolean(env.ANTHROPIC_API_KEY?.trim()),
        pinecone: Boolean(env.PINECONE_API_KEY?.trim()),
      },
    };
  });

  // --- Domain Profiles ---
  app.get('/api/profiles', async () => ({
    profiles: await services.metadata.listProfiles(),
  }));

  app.post('/api/profiles', async (req, reply) => {
    const parsed = DomainProfileSchema.safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({ error: 'Invalid profile payload', issues: parsed.error.issues });
    }
    const profile = { ...parsed.data, isBuiltIn: false };
    await services.metadata.saveCustomProfile(profile);
    return reply.code(201).send({ profile });
  });

  app.delete('/api/profiles/:id', async (req, reply) => {
    const { id } = req.params as { id: string };
    const existing = await services.metadata.getProfile(id);
    if (!existing) return reply.code(404).send({ error: 'Profile not found' });
    if (existing.isBuiltIn) {
      return reply.code(400).send({ error: 'Built-in profiles cannot be deleted.' });
    }
    await services.metadata.deleteCustomProfile(id);
    return { deleted: true };
  });

  // --- Workspaces & Documents ---
  app.get('/api/workspaces', async () => {
    await startupSyncPromise;
    return {
      workspaces: await services.metadata.listWorkspaces(),
    };
  });

  app.post('/api/workspaces/sync', async (req, reply) => {
    await startupSyncPromise;
    const body = z
      .object({
        knownWorkspaces: z
          .array(
            z.object({
              id: z.string().min(1),
              name: z.string().min(1).max(80),
              profileId: z.string().min(1).default('general-docs'),
            })
          )
          .optional(),
        activeWorkspaceId: z.string().optional(),
        config: RuntimePipelineConfigSchema.partial().optional(),
      })
      .safeParse(req.body ?? {});

    if (!body.success) {
      return reply.code(400).send({ error: 'Invalid sync payload', issues: body.error.issues });
    }

    for (const kw of body.data.knownWorkspaces ?? []) {
      const existing = await services.metadata.getWorkspace(kw.id);
      if (!existing) {
        await services.metadata.saveWorkspace({
          id: kw.id,
          name: kw.name,
          profileId: kw.profileId,
          createdAt: new Date().toISOString(),
          documentCount: 0,
          chunkCount: 0,
        });
      }
    }

    const effective = resolveEffectiveConfig(env, body.data.config);
    const syncRes = await syncWorkspacesFromPinecone({
      vectorStores: services.vectorStores,
      metadata: services.metadata,
      vectorStoreConfig: effective.vectorStore,
      targetWorkspaceId: body.data.activeWorkspaceId,
    });

    return {
      workspaces: await services.metadata.listWorkspaces(),
      recoveredDocuments: syncRes.recoveredDocuments,
      namespacesChecked: syncRes.namespacesChecked,
    };
  });

  app.post('/api/workspaces', async (req, reply) => {
    const body = z
      .object({
        name: z.string().min(1).max(80),
        profileId: z.string().min(1).default('general-docs'),
      })
      .safeParse(req.body);
    if (!body.success) {
      return reply.code(400).send({ error: 'Invalid workspace payload', issues: body.error.issues });
    }

    const workspace = {
      id: `${body.data.name
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-|-$/g, '')
        .slice(0, 24)}-${crypto.randomBytes(3).toString('hex')}`,
      name: body.data.name.trim(),
      profileId: body.data.profileId,
      createdAt: new Date().toISOString(),
      documentCount: 0,
      chunkCount: 0,
    };
    await services.metadata.saveWorkspace(workspace);
    return reply.code(201).send({ workspace });
  });

  app.patch('/api/workspaces/:id', async (req, reply) => {
    const { id } = req.params as { id: string };
    const existing = await services.metadata.getWorkspace(id);
    if (!existing) return reply.code(404).send({ error: 'Workspace not found' });

    const body = z
      .object({
        name: z.string().min(1).max(80).optional(),
        profileId: z.string().min(1).optional(),
      })
      .safeParse(req.body);
    if (!body.success) {
      return reply.code(400).send({ error: 'Invalid update payload', issues: body.error.issues });
    }

    const updated = {
      ...existing,
      ...(body.data.name ? { name: body.data.name.trim() } : {}),
      ...(body.data.profileId ? { profileId: body.data.profileId } : {}),
    };
    await services.metadata.saveWorkspace(updated);
    return { workspace: updated };
  });

  app.delete('/api/workspaces/:id', async (req, reply) => {
    const { id } = req.params as { id: string };
    if (id === 'default') {
      return reply.code(400).send({ error: 'Default workspace cannot be deleted.' });
    }
    const existing = await services.metadata.getWorkspace(id);
    if (!existing) return reply.code(404).send({ error: 'Workspace not found' });

    const effective = resolveEffectiveConfig(env);
    await services.vectorStores.get('local').deleteWorkspace(id, effective.vectorStore);
    if (effective.vectorStore.pineconeApiKey) {
      await services.vectorStores
        .get('pinecone')
        .deleteWorkspace(id, effective.vectorStore)
        .catch(() => undefined);
    }
    await services.metadata.deleteWorkspace(id);
    await services.cache.deleteByPrefix(`query:${id}:`);
    return { deleted: true };
  });

  app.get('/api/workspaces/:id/documents', async (req, reply) => {
    await startupSyncPromise;
    const { id } = req.params as { id: string };
    const existing = await services.metadata.getWorkspace(id);
    if (!existing) return reply.code(404).send({ error: 'Workspace not found' });
    return { documents: await services.metadata.listDocuments(id) };
  });

  app.delete('/api/workspaces/:id/documents/:docId', async (req, reply) => {
    const { id, docId } = req.params as { id: string; docId: string };
    const { pineconeIndexName } = (req.query as { pineconeIndexName?: string }) ?? {};
    const doc = await services.metadata.getDocument(docId);
    if (!doc || doc.workspaceId !== id) {
      return reply.code(404).send({ error: 'Document not found' });
    }
    const effective = resolveEffectiveConfig(env, {
      vectorStore: {
        provider: doc.vectorStore,
        ...(pineconeIndexName ? { pineconeIndexName } : {}),
      },
    });
    await services.vectorStores
      .get(doc.vectorStore)
      .deleteDocument(id, docId, effective.vectorStore)
      .catch(() => undefined);
    await services.metadata.deleteDocument(docId);
    await services.cache.deleteByPrefix(`query:${id}:`);
    return { deleted: true };
  });

  app.post('/api/workspaces/:id/stats', async (req, reply) => {
    const { id } = req.params as { id: string };
    const parsedConfig = RuntimePipelineConfigSchema.partial().safeParse(
      (req.body as { config?: unknown } | undefined)?.config ?? {}
    );
    if (!parsedConfig.success) {
      return reply.code(400).send({ error: 'Invalid config', issues: parsedConfig.error.issues });
    }
    const effective = resolveEffectiveConfig(env, parsedConfig.data);
    const stats = await services.vectorStores
      .get(effective.vectorStore.provider)
      .getStats(id, effective.vectorStore);
    return { stats };
  });

  // --- Ingestion (Multipart file upload + Direct text paste) ---
  app.post('/api/ingest', async (req, reply) => {
    const parts = req.parts();
    let workspaceId = 'default';
    let rawConfig: Partial<RuntimePipelineConfig> | undefined;
    let fileBuffer: Buffer | undefined;
    let filename = 'document.txt';
    let mimeType = 'text/plain';

    for await (const part of parts) {
      if (part.type === 'file') {
        filename = part.filename || 'document.txt';
        mimeType = part.mimetype || 'text/plain';
        fileBuffer = await part.toBuffer();
      } else {
        const val = String(part.value ?? '');
        if (part.fieldname === 'workspaceId' && val) workspaceId = val;
        if (part.fieldname === 'config' && val) {
          try {
            rawConfig = RuntimePipelineConfigSchema.partial().parse(JSON.parse(val));
          } catch (err) {
            return reply.code(400).send({
              error: 'Invalid config JSON in multipart form',
              detail: err instanceof Error ? err.message : String(err),
            });
          }
        }
      }
    }

    if (!fileBuffer || fileBuffer.byteLength === 0) {
      return reply.code(400).send({ error: 'No non-empty file uploaded.' });
    }

    const effective = resolveEffectiveConfig(env, rawConfig);
    try {
      const result = await services.ingestService.ingest({
        workspaceId,
        filename,
        mimeType,
        buffer: fileBuffer,
        config: effective,
      });
      return reply.code(201).send(result);
    } catch (err) {
      return reply.code(400).send({
        error: err instanceof Error ? err.message : 'Failed to ingest file',
      });
    }
  });

  app.post('/api/ingest/text', async (req, reply) => {
    const body = z
      .object({
        workspaceId: z.string().min(1).default('default'),
        filename: z.string().min(1).max(120).default('pasted-note.md'),
        content: z.string().min(1),
        config: RuntimePipelineConfigSchema.partial().optional(),
      })
      .safeParse(req.body);
    if (!body.success) {
      return reply.code(400).send({ error: 'Invalid text ingest payload', issues: body.error.issues });
    }
    const effective = resolveEffectiveConfig(env, body.data.config);
    try {
      const result = await services.ingestService.ingest({
        workspaceId: body.data.workspaceId,
        filename: body.data.filename,
        mimeType: 'text/plain',
        buffer: Buffer.from(body.data.content, 'utf8'),
        config: effective,
      });
      return reply.code(201).send(result);
    } catch (err) {
      return reply.code(400).send({
        error: err instanceof Error ? err.message : 'Failed to ingest text',
      });
    }
  });

  // --- Query (JSON + SSE Stream) ---
  app.post('/api/query', async (req, reply) => {
    const parsed = QueryRequestSchema.safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({ error: 'Invalid query request', issues: parsed.error.issues });
    }
    const effective = resolveEffectiveConfig(env, parsed.data.config);
    try {
      return await services.queryService.execute(parsed.data, effective);
    } catch (err) {
      return reply.code(400).send({
        error: err instanceof Error ? err.message : 'Query execution failed',
      });
    }
  });

  app.post('/api/query/stream', async (req, reply) => {
    const parsed = QueryRequestSchema.safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({ error: 'Invalid query request', issues: parsed.error.issues });
    }
    const effective = resolveEffectiveConfig(env, parsed.data.config);

    reply.raw.writeHead(200, {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache',
      Connection: 'keep-alive',
    });

    const sendEvent = (event: string, data: unknown) => {
      reply.raw.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    };

    try {
      const response = await services.queryService.execute(parsed.data, effective, (token) => {
        sendEvent('token', { token });
      });
      sendEvent('done', response);
    } catch (err) {
      sendEvent('error', {
        error: err instanceof Error ? err.message : 'Streaming query failed',
      });
    } finally {
      reply.raw.end();
    }
    return reply;
  });

  // --- Eval Harness ---
  app.post('/api/eval', async (req, reply) => {
    const parsed = EvalRunRequestSchema.safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({ error: 'Invalid eval payload', issues: parsed.error.issues });
    }
    const effective = resolveEffectiveConfig(env, parsed.data.config);
    try {
      return await services.evalService.run(parsed.data, effective);
    } catch (err) {
      return reply.code(400).send({
        error: err instanceof Error ? err.message : 'Eval run failed',
      });
    }
  });

  app.post('/api/cache/clear', async () => {
    await services.cache.clear();
    return { cleared: true, stats: services.cache.stats() };
  });

  // --- Built-in Sample Datasets (1-click demo seeding) ---
  app.get('/api/samples', async () => ({
    samples: BUILT_IN_SAMPLES.map((s) => ({
      id: s.id,
      title: s.title,
      profileId: s.profileId,
      filename: s.filename,
      chunkingStrategy: s.chunkingStrategy,
      description: s.description,
      sampleQuestions: s.sampleQuestions,
      sampleEvalCases: s.sampleEvalCases,
    })),
  }));

  app.post('/api/workspaces/:id/seed-sample', async (req, reply) => {
    const { id } = req.params as { id: string };
    const body = z
      .object({
        sampleId: z.string().min(1),
        config: RuntimePipelineConfigSchema.partial().optional(),
      })
      .safeParse(req.body);
    if (!body.success) {
      return reply.code(400).send({ error: 'Invalid seed payload', issues: body.error.issues });
    }
    const sample = BUILT_IN_SAMPLES.find((s) => s.id === body.data.sampleId);
    if (!sample) {
      return reply.code(404).send({ error: `Sample "${body.data.sampleId}" not found.` });
    }

    const existingWs = await services.metadata.getWorkspace(id);
    if (!existingWs) {
      return reply.code(404).send({ error: 'Workspace not found' });
    }
    await services.metadata.saveWorkspace({ ...existingWs, profileId: sample.profileId });

    const baseDefaults = buildDefaultPipelineConfig(env);
    const effective = resolveEffectiveConfig(env, {
      ...body.data.config,
      chunking: {
        ...baseDefaults.chunking,
        ...body.data.config?.chunking,
        strategy: sample.chunkingStrategy,
      },
    });

    try {
      const ingestResult = await services.ingestService.ingest({
        workspaceId: id,
        filename: sample.filename,
        mimeType: 'text/plain',
        buffer: Buffer.from(sample.content, 'utf8'),
        config: effective,
      });
      return reply.code(201).send({
        ...ingestResult,
        sample: {
          id: sample.id,
          profileId: sample.profileId,
          sampleEvalCases: sample.sampleEvalCases,
        },
      });
    } catch (err) {
      return reply.code(400).send({
        error: err instanceof Error ? err.message : 'Failed to seed sample',
      });
    }
  });

  // --- Live Provider Connectivity Probe ---
  app.post('/api/providers/probe', async (req, reply) => {
    const body = z
      .object({
        workspaceId: z.string().default('default'),
        config: RuntimePipelineConfigSchema.partial().optional(),
      })
      .safeParse(req.body ?? {});
    if (!body.success) {
      return reply.code(400).send({ error: 'Invalid probe payload', issues: body.error.issues });
    }
    const effective = resolveEffectiveConfig(env, body.data.config);

    const probeLlm = async () => {
      const t0 = performance.now();
      try {
        const res = await services.llms
          .get(effective.llm.provider)
          .generate(
            [{ role: 'user', content: 'Reply with OK only.' }],
            { ...effective.llm, maxTokens: 16, temperature: 0 }
          );
        return {
          ok: true,
          provider: effective.llm.provider,
          model: res.modelUsed,
          latencyMs: Math.round(performance.now() - t0),
          detail: `Responded (${res.totalTokens ?? '?'} tokens)`,
        };
      } catch (err) {
        return {
          ok: false,
          provider: effective.llm.provider,
          model: effective.llm.model,
          latencyMs: Math.round(performance.now() - t0),
          detail: err instanceof Error ? err.message : String(err),
        };
      }
    };

    const probeEmbedding = async () => {
      const t0 = performance.now();
      try {
        const res = await services.embeddings
          .get(effective.embedding.provider)
          .embed(['connectivity probe'], effective.embedding);
        return {
          ok: true,
          provider: effective.embedding.provider,
          model: res.modelUsed,
          dimensions: res.dimensions,
          latencyMs: Math.round(performance.now() - t0),
          detail: `${res.dimensions}-dim vector generated`,
        };
      } catch (err) {
        return {
          ok: false,
          provider: effective.embedding.provider,
          model: effective.embedding.model,
          latencyMs: Math.round(performance.now() - t0),
          detail: err instanceof Error ? err.message : String(err),
        };
      }
    };

    const probeVectorStore = async () => {
      const t0 = performance.now();
      try {
        const stats = await services.vectorStores
          .get(effective.vectorStore.provider)
          .getStats(body.data.workspaceId, effective.vectorStore);
        return {
          ok: true,
          provider: stats.provider,
          totalVectors: stats.totalVectors,
          dimensions: stats.dimensions,
          latencyMs: Math.round(performance.now() - t0),
          detail: stats.details ?? 'Connected',
        };
      } catch (err) {
        return {
          ok: false,
          provider: effective.vectorStore.provider,
          latencyMs: Math.round(performance.now() - t0),
          detail: err instanceof Error ? err.message : String(err),
        };
      }
    };

    const [llm, embedding, vectorStore] = await Promise.all([
      probeLlm(),
      probeEmbedding(),
      probeVectorStore(),
    ]);

    return { llm, embedding, vectorStore };
  });

  // --- Live Model Discovery Endpoint ---
  app.post('/api/providers/models', async (req, reply) => {
    const body = z
      .object({
        kind: z.enum(['llm', 'embedding']).default('llm'),
        provider: z.string().min(1),
        apiKey: z.string().optional(),
        baseUrl: z.string().optional(),
      })
      .safeParse(req.body);
    if (!body.success) {
      return reply.code(400).send({ error: 'Invalid model discovery request', issues: body.error.issues });
    }

    if (body.data.kind === 'llm') {
      const providerId = LLMProviderIdSchema.parse(body.data.provider);
      const effective = resolveEffectiveConfig(env, {
        llm: {
          provider: providerId,
          model: 'placeholder',
          apiKey: body.data.apiKey,
          baseUrl: body.data.baseUrl,
          temperature: 0.2,
          maxTokens: 1024,
        },
      });
      const models = await discoverLlmModels(
        providerId,
        effective.llm.apiKey,
        effective.llm.baseUrl
      );
      return { provider: providerId, kind: 'llm', models };
    }

    const embId = EmbeddingProviderIdSchema.parse(body.data.provider);
    const effective = resolveEffectiveConfig(env, {
      embedding: {
        provider: embId,
        model: 'placeholder',
        apiKey: body.data.apiKey,
        baseUrl: body.data.baseUrl,
        autoFallbackToLocal: true,
      },
    });
    const models = await discoverEmbeddingModels(
      embId,
      effective.embedding.apiKey,
      effective.embedding.baseUrl
    );
    return { provider: embId, kind: 'embedding', models };
  });

  // --- Pinecone Index Discovery & Creation ---
  app.post('/api/providers/pinecone/indexes', async (req, reply) => {
    const body = z
      .object({
        pineconeApiKey: z.string().optional(),
      })
      .safeParse(req.body ?? {});
    if (!body.success) {
      return reply.code(400).send({ error: 'Invalid request', issues: body.error.issues });
    }
    const apiKey = body.data.pineconeApiKey?.trim() || env.PINECONE_API_KEY?.trim();
    if (!apiKey) {
      return reply.code(400).send({ error: 'Missing Pinecone API key.' });
    }
    try {
      const indexes = await listPineconeIndexes(apiKey);
      return { indexes };
    } catch (err) {
      return reply.code(400).send({
        error: err instanceof Error ? err.message : 'Failed to list Pinecone indexes',
      });
    }
  });

  app.post('/api/providers/pinecone/create-index', async (req, reply) => {
    const body = z
      .object({
        pineconeApiKey: z.string().optional(),
        name: z
          .string()
          .min(1)
          .max(45)
          .regex(/^[a-z0-9-]+$/, 'Index name must be lowercase alphanumeric and hyphens only')
          .default('nexus-rag'),
        dimension: z.number().int().min(1).max(20000).default(768),
      })
      .safeParse(req.body ?? {});
    if (!body.success) {
      return reply.code(400).send({ error: 'Invalid index creation request', issues: body.error.issues });
    }
    const apiKey = body.data.pineconeApiKey?.trim() || env.PINECONE_API_KEY?.trim();
    if (!apiKey) {
      return reply.code(400).send({ error: 'Missing Pinecone API key.' });
    }
    try {
      const created = await createPineconeServerlessIndex(
        apiKey,
        body.data.name,
        body.data.dimension
      );
      await services.cache.deleteByPrefix('catalog:live-models:');
      return reply.code(201).send({ index: created });
    } catch (err) {
      return reply.code(400).send({
        error: err instanceof Error ? err.message : 'Failed to create Pinecone index',
      });
    }
  });

  // --- MCP-Compatible Tool Discovery & Invocation ---
  app.get('/api/mcp/tools', async () => ({
    protocol: 'mcp-compatible-v1',
    tools: services.queryService.getToolRegistry().listSpecs(),
  }));

  app.post('/api/mcp/call', async (req, reply) => {
    const body = z
      .object({
        workspaceId: z.string().min(1).default('default'),
        name: z.string().min(1),
        arguments: z.record(z.unknown()).default({}),
        config: RuntimePipelineConfigSchema.partial().optional(),
      })
      .safeParse(req.body);
    if (!body.success) {
      return reply.code(400).send({ error: 'Invalid MCP tool call', issues: body.error.issues });
    }
    const effective = resolveEffectiveConfig(env, body.data.config);
    try {
      const result = await services.queryService.getToolRegistry().execute(
        body.data.name,
        body.data.arguments,
        {
          workspaceId: body.data.workspaceId,
          config: effective,
          citedHits: new Map(),
          metrics: { embeddingMs: 0, retrievalMs: 0 },
        }
      );
      return {
        content: [{ type: 'text', text: result.outputText }],
        metadata: result.metadata ?? {},
      };
    } catch (err) {
      return reply.code(400).send({
        error: err instanceof Error ? err.message : 'MCP tool execution failed',
      });
    }
  });

  // --- Single-URL Production Static Serving ---
  if (env.SERVE_STATIC) {
    const __dirname = path.dirname(fileURLToPath(import.meta.url));
    const webDist = path.resolve(__dirname, '../../../../web/dist');
    if (fs.existsSync(webDist)) {
      await app.register(fastifyStatic, {
        root: webDist,
        prefix: '/',
        wildcard: false,
      });

      app.setNotFoundHandler(async (req, reply) => {
        if (req.url.startsWith('/api') || req.url.startsWith('/docs')) {
          return reply.code(404).send({ error: 'Route not found' });
        }
        return reply.sendFile('index.html');
      });
    }
  }

  return app;
}
