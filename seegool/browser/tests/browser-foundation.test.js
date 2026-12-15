/**
 * Seegool Sovereign Browser — W10 tests
 * Creator: Zachary Dakota Hulse
 */
import test from "node:test";
import assert from "node:assert/strict";
import { decideRequest } from "../src/privacy/policy.js";
import { evaluateConsensus } from "../src/consensus/verification.js";

test("blocks known trackers by default", () => {
  assert.equal(decideRequest({requestType:"tracker",thirdParty:true}).action, "block");
});

test("unknown or incomplete request metadata fails closed", () => {
  assert.equal(decideRequest({requestType:"unknown",thirdParty:true}).action, "block");
  assert.equal(decideRequest({requestType:"content"}).action, "block");
});

test("third-party non-tracking request requires consent", () => {
  assert.equal(decideRequest({requestType:"content",thirdParty:true}).action, "require-user-consent");
});

test("first-party non-tracking request is allowed", () => {
  assert.equal(decideRequest({requestType:"content",thirdParty:false}).action, "allow");
});

test("explicit tracker exception still requires user consent", () => {
  assert.equal(decideRequest({requestType:"tracker",thirdParty:true,userException:true}).action, "require-user-consent");
});

test("consensus requires every independent reviewer to affirm same commit", () => {
  const result = evaluateConsensus({
    commit:"abc123",
    author:"W10",
    requiredReviewers:["W08","W01"],
    reviews:[
      {reviewer:"W08",commit:"abc123",decision:1,evidence:"reproduced passkey boundary tests"},
      {reviewer:"W01",commit:"abc123",decision:1,evidence:"reproduced query isolation tests"}
    ]
  });
  assert.equal(result.accepted,true);
});

test("consensus blocks on needs-evidence", () => {
  const result = evaluateConsensus({
    commit:"abc123", author:"W10", requiredReviewers:["W08"],
    reviews:[{reviewer:"W08",commit:"abc123",decision:0,evidence:"missing threat review"}]
  });
  assert.equal(result.accepted,false);
  assert.equal(result.reason,"evidence-required");
});

test("consensus blocks self-review", () => {
  const result = evaluateConsensus({
    commit:"abc123", author:"W10", requiredReviewers:["W10"],
    reviews:[{reviewer:"W10",commit:"abc123",decision:1,evidence:"self approved"}]
  });
  assert.equal(result.accepted,false);
});
