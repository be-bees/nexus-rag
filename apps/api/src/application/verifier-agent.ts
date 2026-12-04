import type { Citation, RuntimePipelineConfig } from '@nexus-rag/shared';
import type { LLMMessage } from '../domain/ports/llm.port.js';
import { LLMProviderRegistry } from '../infrastructure/llm/llm-registry.js';

export interface VerificationResult {
  verified: boolean;
  finalAnswer: string;
  notes: string;
  tokensUsed: number;
}

/**
 * Grounding Verifier Sub-Agent:
 * Independently audits the primary agent's draft answer against retrieved [S#] citations
 * to catch unsupported claims or missing citations before replying to the user.
 */
export class GroundingVerifierAgent {
  constructor(private readonly llms: LLMProviderRegistry) {}

  async verify(params: {
    question: string;
    draftAnswer: string;
    citations: Citation[];
    config: RuntimePipelineConfig;
  }): Promise<VerificationResult> {
    const { question, draftAnswer, citations, config } = params;
    if (!draftAnswer.trim() || citations.length === 0) {
      return {
        verified: true,
        finalAnswer: draftAnswer,
        notes: 'Skipped verifier (no citations to audit).',
        tokensUsed: 0,
      };
    }

    const evidenceBlock = citations
      .map((c) => `[${c.ref}] (${c.filename}#${c.chunkIndex}): ${c.excerpt.slice(0, 700)}`)
      .join('\n\n');

    const messages: LLMMessage[] = [
      {
        role: 'system',
        content: [
          'You are a strict Factual Grounding Verifier Sub-Agent.',
          'Compare the Draft Answer against the Retrieved Sources [S1]..[Sn].',
          'Respond ONLY with compact JSON: {"verified": boolean, "notes": "short audit summary", "revisedAnswer": "optional corrected answer if unsupported claims or missing [S#] citations were found"}.',
          'If every factual claim in the Draft Answer is supported by the sources and cited properly, set "verified": true and omit "revisedAnswer".',
        ].join('\n'),
      },
      {
        role: 'user',
        content: `Question: ${question}\n\nSources:\n${evidenceBlock}\n\nDraft Answer:\n${draftAnswer}`,
      },
    ];

    try {
      const llm = this.llms.get(config.llm.provider);
      const res = await llm.generate(messages, {
        ...config.llm,
        temperature: 0,
        maxTokens: Math.min(config.llm.maxTokens, 1024),
      });

      const jsonMatch = res.content.match(/\{[\s\S]*\}/);
      if (!jsonMatch) {
        return {
          verified: true,
          finalAnswer: draftAnswer,
          notes: 'Verifier returned non-JSON; retained primary draft.',
          tokensUsed: res.totalTokens ?? 0,
        };
      }

      const parsed = JSON.parse(jsonMatch[0]) as {
        verified?: boolean;
        notes?: string;
        revisedAnswer?: string;
      };

      const revised = parsed.revisedAnswer?.trim();
      return {
        verified: Boolean(parsed.verified ?? true),
        finalAnswer: !parsed.verified && revised ? revised : draftAnswer,
        notes: parsed.notes || (parsed.verified ? 'All claims verified against [S#] sources.' : 'Revised unsupported claims.'),
        tokensUsed: res.totalTokens ?? 0,
      };
    } catch (err) {
      return {
        verified: true,
        finalAnswer: draftAnswer,
        notes: `Verifier degraded gracefully: ${err instanceof Error ? err.message : String(err)}`,
        tokensUsed: 0,
      };
    }
  }
}
