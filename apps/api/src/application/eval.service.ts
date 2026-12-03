import type {
  EvalCaseResult,
  EvalRunRequest,
  EvalSummary,
  RuntimePipelineConfig,
} from '@nexus-rag/shared';
import { hasInlineCitations, looksLikeAbstention } from './guardrails.js';
import { QueryService } from './query.service.js';

export class EvalService {
  constructor(private readonly queryService: QueryService) {}

  async run(request: EvalRunRequest, baseConfig: RuntimePipelineConfig): Promise<EvalSummary> {
    const evalConfig: RuntimePipelineConfig = {
      ...baseConfig,
      cache: {
        ...baseConfig.cache,
        bypassCache: true,
      },
    };

    const results: EvalCaseResult[] = [];

    for (const evalCase of request.cases) {
      const response = await this.queryService.execute(
        {
          workspaceId: request.workspaceId,
          question: evalCase.question,
          profileId: request.profileId,
          history: [],
        },
        evalConfig
      );

      const lowerAnswer = response.answer.toLowerCase();
      const matchedKeywords = evalCase.expectedKeywords.filter((kw) =>
        lowerAnswer.includes(kw.toLowerCase())
      );
      const keywordRecall =
        evalCase.expectedKeywords.length > 0
          ? matchedKeywords.length / evalCase.expectedKeywords.length
          : 1;

      const hasCitations = hasInlineCitations(response.answer) || response.citations.length > 0;
      const matchedExpectedFile = evalCase.expectedFilename
        ? response.citations.some(
            (c) => c.filename.toLowerCase() === evalCase.expectedFilename!.toLowerCase()
          )
        : true;

      const abstained = looksLikeAbstention(response.answer) || response.citations.length === 0;
      const abstentionAccurate = evalCase.expectAbstention ? abstained : !abstained;

      const passed = evalCase.expectAbstention
        ? abstentionAccurate
        : keywordRecall >= 0.5 && hasCitations && matchedExpectedFile;

      const reasons: string[] = [];
      if (!abstentionAccurate) {
        reasons.push(evalCase.expectAbstention ? 'Failed to abstain' : 'Abstained unexpectedly');
      }
      if (!evalCase.expectAbstention && keywordRecall < 0.5) {
        reasons.push(`Keyword recall ${(keywordRecall * 100).toFixed(0)}% < 50%`);
      }
      if (!evalCase.expectAbstention && !matchedExpectedFile) {
        reasons.push(`Expected file "${evalCase.expectedFilename}" not retrieved`);
      }

      results.push({
        id: evalCase.id,
        question: evalCase.question,
        passed,
        keywordRecall: Number(keywordRecall.toFixed(2)),
        hasCitations,
        matchedExpectedFile,
        abstentionAccurate,
        latencyMs: response.telemetry.totalMs,
        answerPreview: response.answer.slice(0, 220),
        reason: reasons.length > 0 ? reasons.join('; ') : 'Passed all checks',
      });
    }

    const total = results.length;
    const passedCases = results.filter((r) => r.passed).length;

    return {
      totalCases: total,
      passedCases,
      passRate: Number((passedCases / Math.max(1, total)).toFixed(2)),
      avgKeywordRecall: Number(
        (results.reduce((s, r) => s + r.keywordRecall, 0) / Math.max(1, total)).toFixed(2)
      ),
      citationRate: Number(
        (results.filter((r) => r.hasCitations).length / Math.max(1, total)).toFixed(2)
      ),
      avgLatencyMs: Math.round(
        results.reduce((s, r) => s + r.latencyMs, 0) / Math.max(1, total)
      ),
      results,
    };
  }
}
