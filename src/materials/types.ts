import type { MeshPhysicalMaterialParameters } from 'three';
export type MaterialPreset = 'gem' | 'sheer-fabric' | 'gold';
export type ShaderQuality = 'full' | 'fallback';
export interface ShaderBudgetConfig { maxPrograms: number; maxComplexity: number; }
export interface ShaderBudgetSnapshot extends ShaderBudgetConfig { activePrograms: number; activeComplexity: number; rejectedReservations: number; }
export interface MaterialBuildOptions { programKey?: string; allowFallback?: boolean; parameters?: MeshPhysicalMaterialParameters; }
export interface MaterialBuildResult {
  material: import('three').MeshPhysicalMaterial;
  preset: MaterialPreset;
  quality: ShaderQuality;
  programKey: string | null;
  /** Update time-dependent shader accents after the material has compiled. */
  setTime: (timeSeconds: number) => void;
  /** Set shader accent strength in the inclusive range [0, 1]. */
  setEffectStrength: (strength: number) => void;
  release: () => void;
}
