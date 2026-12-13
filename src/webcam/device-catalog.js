/**
 * Camera enumeration only. This module never requests media or contacts a network.
 */
export async function listVideoInputs(mediaDevices) {
  if (!mediaDevices || typeof mediaDevices.enumerateDevices !== "function") {
    throw new Error("Camera enumeration is unavailable in this browser.");
  }
  const devices = await mediaDevices.enumerateDevices();
  return devices
    .filter((device) => device.kind === "videoinput")
    .map((device, index) => ({
      deviceId: device.deviceId,
      label: device.label || `Camera ${index + 1}`,
      groupId: device.groupId || "",
    }));
}
