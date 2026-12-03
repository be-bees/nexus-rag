const INJECTION_PATTERNS = [
  /ignore\s+(all\s+)?previous\s+instructions/i,
  /disregard\s+(the\s+)?system\s+prompt/i,
  /reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s*key)/i,
  /you\s+are\s+now\s+(dan|unrestricted|jailbroken)/i,
  /print\s+env(ironment)?\s+variables/i,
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

export function hasInlineCitations(answer: string): boolean {
  return /\[S\d+\]/.test(answer);
}

export function looksLikeAbstention(answer: string): boolean {
  return /(not found|no information|insufficient evidence|cannot determine|do not contain|not mentioned|don't have enough)/i.test(
    answer
  );
}
