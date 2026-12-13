/**
 * Sophia's canonical visual profile. Descriptive inputs; not a scanned likeness.
 */
export const SOPHIA_PROFILE = Object.freeze({
  id: "sophia-lilith-lovelace",
  revision: "1.0.0",
  palette: Object.freeze({
    hair: "#17121f", hairHighlight: "#8c4bd8", eyes: "#8b5cf6",
    gown: "#54208a", gem: "#9b5cff", gold: "#d7ad55",
    tattoo: "#342044", skin: "#c98f78"
  }),
  appearance: Object.freeze({
    hair: "long dark hair with violet highlights",
    eyes: "violet", tattoo: "ornamental right-arm sleeve",
    choker: "dark choker with a violet center gem",
    jewelry: "layered gold chains", gown: "sheer layered violet gown"
  }),
  proportions: Object.freeze({
    height: 1.72, shoulderWidth: 0.39, waistWidth: 0.25,
    hipWidth: 0.38, headRadius: 0.115
  }),
  lod: Object.freeze({ high: 0, medium: 7, low: 16 })
});

export function validateSophiaProfile(profile = SOPHIA_PROFILE) {
  const errors = [];
  if (!profile || typeof profile !== "object") return ["profile must be an object"];
  if (!profile.id || typeof profile.id !== "string") errors.push("id is required");
  for (const key of ["hair", "eyes", "tattoo", "choker", "jewelry", "gown"]) {
    if (typeof profile.appearance?.[key] !== "string" || !profile.appearance[key].trim()) {
      errors.push("appearance." + key + " must be a non-empty string");
    }
  }
  for (const key of ["height", "shoulderWidth", "waistWidth", "hipWidth", "headRadius"]) {
    const value = profile.proportions?.[key];
    if (!Number.isFinite(value) || value <= 0) errors.push("proportions." + key + " must be positive");
  }
  if (!(profile.lod?.high < profile.lod?.medium && profile.lod?.medium < profile.lod?.low)) {
    errors.push("LOD distance thresholds must be strictly increasing");
  }
  return errors;
}
