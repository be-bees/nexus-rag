import crypto from 'node:crypto';
import type { AppEnv } from '../../config/env.js';

export const SESSION_COOKIE_NAME = 'nexus_rag_session';
const DEFAULT_TTL_SECONDS = 7 * 24 * 60 * 60;
const RATE_WINDOW_MS = 15 * 60 * 1000;
const MAX_ATTEMPTS_PER_WINDOW = 10;

interface SessionPayload {
  sub: 'reviewer';
  exp: number;
}

export function isPasscodeAuthEnabled(env: AppEnv): boolean {
  return Boolean(env.ACCESS_PASSCODE?.trim());
}

function getSigningSecret(env: AppEnv): string {
  const explicit = env.SESSION_SECRET?.trim();
  if (explicit) return explicit;
  const passcode = env.ACCESS_PASSCODE?.trim() ?? '';
  return crypto.createHash('sha256').update(`${passcode}:nexus-rag-session-v1`).digest('hex');
}

function sha256Digest(value: string): Buffer {
  return crypto.createHash('sha256').update(value, 'utf8').digest();
}

export function verifyPasscodeMatch(candidate: string, configured: string): boolean {
  const a = sha256Digest(candidate);
  const b = sha256Digest(configured);
  return crypto.timingSafeEqual(a, b);
}

export function createSessionToken(env: AppEnv, ttlSeconds = DEFAULT_TTL_SECONDS): string {
  const payload: SessionPayload = {
    sub: 'reviewer',
    exp: Math.floor(Date.now() / 1000) + ttlSeconds,
  };
  const encoded = Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
  const sig = crypto
    .createHmac('sha256', getSigningSecret(env))
    .update(encoded)
    .digest('base64url');
  return `${encoded}.${sig}`;
}

export function verifySessionToken(token: string | undefined, env: AppEnv): boolean {
  if (!token || !token.includes('.')) return false;
  const [encoded, sig] = token.split('.');
  if (!encoded || !sig) return false;

  const expectedSig = crypto
    .createHmac('sha256', getSigningSecret(env))
    .update(encoded)
    .digest('base64url');

  const sigBuf = Buffer.from(sig, 'utf8');
  const expectedBuf = Buffer.from(expectedSig, 'utf8');
  if (sigBuf.length !== expectedBuf.length || !crypto.timingSafeEqual(sigBuf, expectedBuf)) {
    return false;
  }

  try {
    const payload = JSON.parse(
      Buffer.from(encoded, 'base64url').toString('utf8')
    ) as Partial<SessionPayload>;
    if (payload.sub !== 'reviewer' || typeof payload.exp !== 'number') return false;
    return payload.exp > Math.floor(Date.now() / 1000);
  } catch {
    return false;
  }
}

export function parseCookie(cookieHeader: string | undefined, name: string): string | undefined {
  if (!cookieHeader) return undefined;
  const parts = cookieHeader.split(';');
  for (const part of parts) {
    const idx = part.indexOf('=');
    if (idx <= 0) continue;
    const key = part.slice(0, idx).trim();
    if (key === name) {
      return decodeURIComponent(part.slice(idx + 1).trim());
    }
  }
  return undefined;
}

export function serializeSessionCookie(
  value: string,
  maxAgeSeconds: number,
  isHttps: boolean
): string {
  const attrs = [
    `${SESSION_COOKIE_NAME}=${encodeURIComponent(value)}`,
    'Path=/',
    'HttpOnly',
    'SameSite=Lax',
    `Max-Age=${Math.max(0, Math.floor(maxAgeSeconds))}`,
  ];
  if (isHttps) {
    attrs.push('Secure');
  }
  return attrs.join('; ');
}

export class LoginAttemptLimiter {
  private readonly attempts = new Map<string, number[]>();

  isBlocked(ip: string, now = Date.now()): boolean {
    const recent = (this.attempts.get(ip) ?? []).filter((ts) => now - ts < RATE_WINDOW_MS);
    if (recent.length === 0) {
      this.attempts.delete(ip);
      return false;
    }
    this.attempts.set(ip, recent);
    return recent.length >= MAX_ATTEMPTS_PER_WINDOW;
  }

  recordFailure(ip: string, now = Date.now()): void {
    const recent = (this.attempts.get(ip) ?? []).filter((ts) => now - ts < RATE_WINDOW_MS);
    recent.push(now);
    this.attempts.set(ip, recent);
  }

  clear(ip: string): void {
    this.attempts.delete(ip);
  }
}
