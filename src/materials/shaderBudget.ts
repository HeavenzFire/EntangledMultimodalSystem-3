import type { ShaderBudgetConfig, ShaderBudgetSnapshot } from './types';
const DEFAULTS: ShaderBudgetConfig = { maxPrograms: 8, maxComplexity: 24 };
interface Reservation { complexity: number; references: number; }
/** Deterministic admission budget; not a GPU driver compile-time predictor. */
export class ShaderCompileBudget {
  private readonly reservations = new Map<string, Reservation>();
  private rejected = 0;
  private readonly config: ShaderBudgetConfig;
  constructor(config: Partial<ShaderBudgetConfig> = {}) {
    this.config = { ...DEFAULTS, ...config };
    if (!Number.isInteger(this.config.maxPrograms) || this.config.maxPrograms < 0) throw new RangeError('maxPrograms must be a non-negative integer');
    if (!Number.isFinite(this.config.maxComplexity) || this.config.maxComplexity < 0) throw new RangeError('maxComplexity must be non-negative');
  }
  reserve(key: string, complexity: number): (() => void) | null {
    if (!key || !Number.isFinite(complexity) || complexity < 0) throw new TypeError('A non-empty program key and non-negative complexity are required');
    const existing = this.reservations.get(key);
    if (existing) {
      if (existing.complexity !== complexity) throw new Error('Program key reused with a different complexity: ' + key);
      existing.references += 1;
      return this.releaseHandle(key);
    }
    if (this.reservations.size >= this.config.maxPrograms || this.activeComplexity + complexity > this.config.maxComplexity) {
      this.rejected += 1; return null;
    }
    this.reservations.set(key, { complexity, references: 1 });
    return this.releaseHandle(key);
  }
  private releaseHandle(key: string): () => void {
    let released = false;
    return () => {
      if (released) return;
      released = true;
      const entry = this.reservations.get(key);
      if (!entry) return;
      entry.references -= 1;
      if (entry.references <= 0) this.reservations.delete(key);
    };
  }
  get activeComplexity(): number {
    let total = 0;
    for (const entry of this.reservations.values()) total += entry.complexity;
    return total;
  }
  snapshot(): ShaderBudgetSnapshot {
    return { ...this.config, activePrograms: this.reservations.size, activeComplexity: this.activeComplexity, rejectedReservations: this.rejected };
  }
}
export const defaultShaderBudget = new ShaderCompileBudget();
