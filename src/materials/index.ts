import { MeshPhysicalMaterial, type MeshPhysicalMaterialParameters } from 'three';
import type { MaterialBuildOptions, MaterialBuildResult, MaterialPreset } from './types';
import { applyPresetShader, SHADER_COMPLEXITY } from './shaderSources';
import { defaultShaderBudget, ShaderCompileBudget } from './shaderBudget';
const PRESETS: Record<MaterialPreset, MeshPhysicalMaterialParameters> = {
  gem: { color: 0x63c7e8, metalness: 0.08, roughness: 0.12, transmission: 0.92, thickness: 1.35, ior: 2.1, clearcoat: 1, clearcoatRoughness: 0.04, attenuationColor: 0x72d9f5, attenuationDistance: 1.8, envMapIntensity: 1.35 },
  'sheer-fabric': { color: 0xe6e0f2, metalness: 0, roughness: 0.78, transparent: true, opacity: 0.42, alphaTest: 0.02, side: 2, depthWrite: false, sheen: 1, sheenColor: 0xd8c9f5, sheenRoughness: 0.72 },
  gold: { color: 0xffc85a, metalness: 1, roughness: 0.23, envMapIntensity: 1.8, clearcoat: 0.32, clearcoatRoughness: 0.2 },
};
export { ShaderCompileBudget } from './shaderBudget';
export type { MaterialBuildOptions, MaterialBuildResult, MaterialPreset, ShaderBudgetConfig, ShaderBudgetSnapshot, ShaderQuality } from './types';
/** Build a PBR material with bounded shader accents; exhaustion returns PBR-only by default. */
export function createHeavenzFireMaterial(preset: MaterialPreset, options: MaterialBuildOptions = {}, budget: ShaderCompileBudget = defaultShaderBudget): MaterialBuildResult {
  const base = PRESETS[preset];
  if (!base) throw new RangeError('Unknown material preset: ' + String(preset));
  const programKey = options.programKey ?? 'hf-material:' + preset + ':v1';
  const releaseReservation = budget.reserve(programKey, SHADER_COMPLEXITY[preset]);
  if (!releaseReservation) {
    if (options.allowFallback === false) throw new Error('Shader budget exhausted for ' + programKey);
    const material = new MeshPhysicalMaterial({ ...base, ...options.parameters, name: 'HeavenzFire/' + preset + '/PBR-fallback' });
    return { material, preset, quality: 'fallback', programKey: null, setTime: () => undefined, setEffectStrength: () => undefined, release: () => material.dispose() };
  }
  const material = new MeshPhysicalMaterial({ ...base, ...options.parameters, name: 'HeavenzFire/' + preset });
  let shaderUniforms: Record<string, { value: unknown }> | null = null;
  let released = false;
  material.onBeforeCompile = (shader) => {
    applyPresetShader(preset, shader);
    shaderUniforms = shader.uniforms;
  };
  material.customProgramCacheKey = () => 'heavenzfire-materials-v1:' + preset;
  const setTime = (seconds: number) => {
    if (!Number.isFinite(seconds)) throw new TypeError('Shader time must be finite');
    if (!released && shaderUniforms?.hfTime) shaderUniforms.hfTime.value = seconds;
  };
  const setEffectStrength = (strength: number) => {
    if (!Number.isFinite(strength)) throw new TypeError('Effect strength must be finite');
    if (!released && shaderUniforms?.hfEffectStrength) shaderUniforms.hfEffectStrength.value = Math.max(0, Math.min(1, strength));
  };
  const release = () => { if (released) return; released = true; material.dispose(); releaseReservation(); };
  return { material, preset, quality: 'full', programKey, setTime, setEffectStrength, release };
}
export function createPbrFallback(preset: MaterialPreset, parameters: MeshPhysicalMaterialParameters = {}): MeshPhysicalMaterial {
  const base = PRESETS[preset];
  if (!base) throw new RangeError('Unknown material preset: ' + String(preset));
  return new MeshPhysicalMaterial({ ...base, ...parameters, name: 'HeavenzFire/' + preset + '/PBR-fallback' });
}
