export interface CacheStats {
  provider: 'memory' | 'redis';
  hits: number;
  misses: number;
  entries: number;
}

export interface CachePort {
  get<T>(key: string): Promise<T | undefined>;
  set<T>(key: string, value: T, ttlSeconds: number): Promise<void>;
  deleteByPrefix(prefix: string): Promise<void>;
  clear(): Promise<void>;
  stats(): CacheStats;
}
