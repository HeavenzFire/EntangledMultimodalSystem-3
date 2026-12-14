import type { MeshPhysicalMaterialParameters } from 'three';
export type MaterialPreset = 'gem' | 'sheer-fabric' | 'gold';
export type ShaderQuality = 'full' | 'fallback';
export interface ShaderBudgetConfig { maxPrograms: number; maxComplexity: number; }
export interface ShaderBudgetSnapshot extends ShaderBudgetConfig { activePrograms: number; activeComplexity: number; rejectedReservations: number; }
export interface MaterialBuildOptions { programKey?: string; allowFallback?: boolean; parameters?: MeshPhysicalMaterialParameters; }
export interface MaterialBuildResult { material: import('three').MeshPhysicalMaterial; preset: MaterialPreset; quality: ShaderQuality; programKey: string | null; release: () => void; }
