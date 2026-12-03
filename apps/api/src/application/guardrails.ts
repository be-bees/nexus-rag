const INJECTION_PATTERNS = [
  /ignore\s+(all\s+)?previous\s+instructions/i,
  /disregard\s+(the\s+)?system\s+prompt/i,
  /reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s*key)/i,
  /you\s+are\s+now\s+(dan|unrestricted|jailbroken)/i,
  /print\s+env(ironment)?\s+variables/i,
];

const XSS_PATTERNS = [
  /<\s*script\b/i,
  /javascript\s*:/i,
  /vbscript\s*:/i,
  /\bon(?:load|error|click|mouseover|focus|submit)\s*=/i,
];

export interface GuardrailCheckResult {
  allowed: boolean;
  reason?: string;
}

export function checkInputGuardrails(
  question: string,
  enableInjectionGuard: boolean
): GuardrailCheckResult {
  const trimmed = question.trim();
  if (!trimmed) {
    return { allowed: false, reason: 'Question cannot be empty.' };
  }
  for (const pattern of XSS_PATTERNS) {
    if (pattern.test(trimmed)) {
      return {
        allowed: false,
        reason: 'Blocked by XSS/script guardrail: active HTML/script payloads are not permitted.',
      };
    }
  }
  if (enableInjectionGuard) {
    for (const pattern of INJECTION_PATTERNS) {
      if (pattern.test(trimmed)) {
        return {
          allowed: false,
          reason:
            'Blocked by prompt-injection guardrail: query attempts to override system instructions or exfiltrate secrets.',
        };
      }
    }
  }
  return { allowed: true };
}

/**
 * Strips null/control bytes and neutralizes active HTML/script tags from ingested text
 * so uploaded/pasted content is strictly passive plain text.
 */
export function sanitizeIngestedText(raw: string): string {
  return raw
    .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, '')
    .replace(/<\s*\/?\s*script\b[^>]*>/gi, '[script-removed]')
    .replace(/javascript\s*:/gi, 'javascript_blocked:');
}

export function hasInlineCitations(answer: string): boolean {
  return /\[S\d+\]/.test(answer);
}

export function looksLikeAbstention(answer: string): boolean {
  return /(not found|no information|insufficient evidence|cannot determine|do not contain|not mentioned|don't have enough)/i.test(
    answer
  );
}
