'use strict';
class PluginSecurityError extends Error {
  constructor(code, message) { super(message); this.name = 'PluginSecurityError'; this.code = code; }
}
module.exports = { PluginSecurityError };
