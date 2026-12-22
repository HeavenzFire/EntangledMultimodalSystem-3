'use strict';

const random = require('./random');
const cycle = require('./world-cycle');
const generator = require('./world-generator');

module.exports = { ...random, ...cycle, ...generator };
