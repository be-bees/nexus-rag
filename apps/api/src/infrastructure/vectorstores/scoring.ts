import type { StoredChunk, VectorSearchHit } from '../../domain/ports/vector-store.port.js';

export function tokenizeForBm25(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter((t) => t.length >= 2);
}

export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const av = a[i] ?? 0;
    const bv = b[i] ?? 0;
    dot += av * bv;
    normA += av * av;
    normB += bv * bv;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

/**
 * Computes normalized BM25 scores over a collection of chunks.
 */
export function scoreBm25(
  queryText: string,
  chunks: StoredChunk[],
  k1 = 1.5,
  b = 0.75
): Map<string, number> {
  const scores = new Map<string, number>();
  if (chunks.length === 0) return scores;

  const queryTerms = Array.from(new Set(tokenizeForBm25(queryText)));
  if (queryTerms.length === 0) return scores;

  const tokenizedDocs = chunks.map((c) => tokenizeForBm25(c.text));
  const avgDocLen =
    tokenizedDocs.reduce((sum, tokens) => sum + tokens.length, 0) / Math.max(1, chunks.length);

  // Document frequencies
  const df = new Map<string, number>();
  for (const tokens of tokenizedDocs) {
    const unique = new Set(tokens);
    for (const term of queryTerms) {
      if (unique.has(term)) {
        df.set(term, (df.get(term) ?? 0) + 1);
      }
    }
  }

  let maxScore = 0;
  const rawScores: Array<{ id: string; raw: number }> = [];

  for (let i = 0; i < chunks.length; i += 1) {
    const chunk = chunks[i]!;
    const docTokens = tokenizedDocs[i]!;
    const docLen = docTokens.length || 1;
    const tfMap = new Map<string, number>();
    for (const tok of docTokens) {
      tfMap.set(tok, (tfMap.get(tok) ?? 0) + 1);
    }

    let score = 0;
    for (const term of queryTerms) {
      const tf = tfMap.get(term) ?? 0;
      if (tf === 0) continue;
      const nq = df.get(term) ?? 0;
      const idf = Math.log(1 + (chunks.length - nq + 0.5) / (nq + 0.5));
      const num = tf * (k1 + 1);
      const denom = tf + k1 * (1 - b + (b * docLen) / Math.max(1, avgDocLen));
      score += idf * (num / denom);
    }

    if (score > maxScore) maxScore = score;
    rawScores.push({ id: chunk.id, raw: score });
  }

  for (const entry of rawScores) {
    scores.set(entry.id, maxScore > 0 ? entry.raw / maxScore : 0);
  }
  return scores;
}

/**
 * Reciprocal Rank Fusion (RRF) combining dense vector ranks and lexical BM25 ranks.
 */
export function fuseHybridRrf(
  chunks: StoredChunk[],
  vectorScores: Map<string, number>,
  bm25Scores: Map<string, number>,
  topK: number,
  minScore = 0,
  rrfK = 60
): VectorSearchHit[] {
  const vectorRanked = [...chunks]
    .filter((c) => (vectorScores.get(c.id) ?? 0) > 0)
    .sort((a, b) => (vectorScores.get(b.id) ?? 0) - (vectorScores.get(a.id) ?? 0));

  const bm25Ranked = [...chunks]
    .filter((c) => (bm25Scores.get(c.id) ?? 0) > 0)
    .sort((a, b) => (bm25Scores.get(b.id) ?? 0) - (bm25Scores.get(a.id) ?? 0));

  const vecRankMap = new Map<string, number>();
  vectorRanked.forEach((c, idx) => vecRankMap.set(c.id, idx + 1));

  const bm25RankMap = new Map<string, number>();
  bm25Ranked.forEach((c, idx) => bm25RankMap.set(c.id, idx + 1));

  const hits: VectorSearchHit[] = [];
  for (const chunk of chunks) {
    const vRank = vecRankMap.get(chunk.id);
    const bRank = bm25RankMap.get(chunk.id);
    if (vRank === undefined && bRank === undefined) continue;

    const rrfScore =
      (vRank !== undefined ? 1 / (rrfK + vRank) : 0) +
      (bRank !== undefined ? 1 / (rrfK + bRank) : 0);

    // Normalize RRF relative to theoretical max (2 / (rrfK + 1)) for readable 0..1 UI scores
    const normalized = rrfScore / (2 / (rrfK + 1));
    if (normalized < minScore) continue;

    hits.push({
      chunk,
      score: Number(normalized.toFixed(4)),
      vectorScore: Number((vectorScores.get(chunk.id) ?? 0).toFixed(4)),
      bm25Score: Number((bm25Scores.get(chunk.id) ?? 0).toFixed(4)),
    });
  }

  return hits.sort((a, b) => b.score - a.score).slice(0, topK);
}
