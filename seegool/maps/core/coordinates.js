// Seegool Maps — W05 | Creator: Zachary Dakota Hulse
// Pure WGS84 primitives. No I/O and no location acquisition.
export function isValidCoordinate(value) {
  return Boolean(value && Number.isFinite(value.latitude) && Number.isFinite(value.longitude) && value.latitude >= -90 && value.latitude <= 90 && value.longitude >= -180 && value.longitude <= 180);
}
export function normalizeCoordinate(value) {
  if (!isValidCoordinate(value)) throw new TypeError("Invalid WGS84 coordinate");
  return Object.freeze({ latitude: Object.is(value.latitude, -0) ? 0 : value.latitude, longitude: Object.is(value.longitude, -0) ? 0 : value.longitude, datum: "WGS84" });
}
export function isValidBoundingBox(box) {
  if (!box || ![box.west, box.south, box.east, box.north].every(Number.isFinite)) return false;
  if (box.west < -180 || box.west > 180 || box.east < -180 || box.east > 180) return false;
  if (box.south < -90 || box.south > 90 || box.north < -90 || box.north > 90) return false;
  return box.south <= box.north;
}