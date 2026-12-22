"""Proposal/voting state machine with quorum and coordinator commit audit."""
from dataclasses import asdict
from datetime import datetime, timezone
from .ledger import canonical_json, sha256_text
from .models import (CommitReceipt, Proposal, ProposalStatus, QuorumPolicy,
                     Tally, Vote, VoteChoice, utc_now)

class GovernanceError(RuntimeError):
    pass

class GovernanceEngine:
    def __init__(self, ledger):
        self.ledger = ledger
        self.ledger.verify()
        self._proposals, self._votes, self._statuses, self._receipts = {}, {}, {}, {}
        self._replay()

    def _replay(self):
        for event in self.ledger.read_events():
            p, kind = event["payload"], event["event_type"]
            if kind == "proposal.created":
                proposal = Proposal(
                    p["proposal_id"], p["title"], p["description"], p["proposer"],
                    tuple(p["electorate"]), QuorumPolicy(**p["policy"]),
                    p["created_at"], p.get("expires_at"), p.get("metadata", {}))
                self._proposals[proposal.proposal_id] = proposal
                self._votes[proposal.proposal_id] = {}
                self._statuses[proposal.proposal_id] = ProposalStatus.OPEN
            elif kind == "vote.cast":
                vote = Vote(p["proposal_id"], p["voter"], VoteChoice(p["choice"]),
                            p["rationale"], p["cast_at"], p["vote_id"])
                self._votes[vote.proposal_id][vote.voter] = vote
            elif kind == "decision.finalized":
                self._statuses[p["proposal_id"]] = ProposalStatus(p["status"])
            elif kind == "proposal.expired":
                self._statuses[p["proposal_id"]] = ProposalStatus.EXPIRED
            elif kind == "coordinator.committed":
                receipt = CommitReceipt(**p["receipt"])
                self._receipts[receipt.proposal_id] = receipt
                self._statuses[receipt.proposal_id] = ProposalStatus.COMMITTED

    def create_proposal(self, title, description, proposer, electorate, policy=None,
                        expires_at=None, metadata=None):
        proposal = Proposal.create(title, description, proposer, electorate,
                                   policy, expires_at, metadata)
        self.ledger.append("proposal.created", {
            "proposal_id": proposal.proposal_id, "title": proposal.title,
            "description": proposal.description, "proposer": proposal.proposer,
            "electorate": list(proposal.electorate), "policy": asdict(proposal.policy),
            "created_at": proposal.created_at, "expires_at": proposal.expires_at,
            "metadata": dict(proposal.metadata)})
        self._proposals[proposal.proposal_id] = proposal
        self._votes[proposal.proposal_id] = {}
        self._statuses[proposal.proposal_id] = ProposalStatus.OPEN
        return proposal

    def _require_open(self, proposal_id, allow_expired=False):
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            raise GovernanceError("unknown proposal")
        current = self._statuses[proposal_id]
        if current != ProposalStatus.OPEN and not (allow_expired and current == ProposalStatus.EXPIRED):
            raise GovernanceError(f"proposal is {current.value}")
        if proposal.expires_at:
            expiry = datetime.fromisoformat(proposal.expires_at.replace("Z", "+00:00"))
            if expiry <= datetime.now(timezone.utc) and not allow_expired:
                self.ledger.append("proposal.expired", {"proposal_id": proposal_id})
                self._statuses[proposal_id] = ProposalStatus.EXPIRED
                raise GovernanceError("proposal voting window has expired")
        return proposal

    def cast_vote(self, proposal_id, voter, choice, rationale=""):
        proposal = self._require_open(proposal_id)
        if voter not in proposal.electorate:
            raise GovernanceError("voter is not in captured electorate")
        if voter == proposal.proposer and not proposal.policy.allow_proposer_vote:
            raise GovernanceError("proposer voting is disabled")
        if voter in self._votes[proposal_id]:
            raise GovernanceError("duplicate vote: votes are immutable")
        try:
            choice = VoteChoice(choice)
        except ValueError as exc:
            raise GovernanceError("choice must be approve, reject, or abstain") from exc
        vote = Vote(proposal_id, voter, choice, rationale)
        self.ledger.append("vote.cast", {
            "proposal_id": proposal_id, "voter": voter, "choice": choice.value,
            "rationale": rationale, "cast_at": vote.cast_at, "vote_id": vote.vote_id})
        self._votes[proposal_id][voter] = vote
        return vote

    def tally(self, proposal_id):
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            raise GovernanceError("unknown proposal")
        votes = list(self._votes[proposal_id].values())
        yes = sum(v.choice == VoteChoice.APPROVE for v in votes)
        no = sum(v.choice == VoteChoice.REJECT for v in votes)
        abstain = sum(v.choice == VoteChoice.ABSTAIN for v in votes)
        eligible = len(proposal.electorate) - (0 if proposal.policy.allow_proposer_vote else 1)
        count = len(votes)
        participation_ratio = count / eligible if eligible else 0.0
        decisive = yes + no
        approval_ratio = yes / decisive if decisive else 0.0
        quorum = eligible > 0 and participation_ratio >= proposal.policy.minimum_participation
        passed = (quorum and yes >= proposal.policy.minimum_approvals
                  and approval_ratio >= proposal.policy.approval_threshold)
        dissent = tuple({"voter": v.voter, "choice": v.choice.value,
                         "rationale": v.rationale}
                        for v in votes if v.choice != VoteChoice.APPROVE or v.rationale.strip())
        return Tally(eligible, count, yes, no, abstain, participation_ratio,
                     approval_ratio, quorum, passed, dissent)

    def finalize(self, proposal_id):
        proposal = self._require_open(proposal_id, allow_expired=True)
        tally = self.tally(proposal_id)
        eligible = tally.eligible
        all_voted = tally.participation == eligible
        expired = bool(proposal.expires_at and
            datetime.fromisoformat(proposal.expires_at.replace("Z", "+00:00"))
            <= datetime.now(timezone.utc))
        if not all_voted and not expired:
            raise GovernanceError("cannot finalize before all eligible votes or expiry")
        status = ProposalStatus.APPROVED if tally.passed else ProposalStatus.REJECTED
        self.ledger.append("decision.finalized", {
            "proposal_id": proposal_id, "status": status.value,
            "tally": asdict(tally), "finalized_at": utc_now()})
        self._statuses[proposal_id] = status
        return tally

    def commit(self, proposal_id, coordinator, artifact_digest):
        if proposal_id not in self._proposals:
            raise GovernanceError("unknown proposal")
        if self._statuses[proposal_id] != ProposalStatus.APPROVED:
            raise GovernanceError("only approved proposals may be committed")
        if not coordinator.strip():
            raise GovernanceError("coordinator identity is required")
        if len(artifact_digest) != 64 or any(c not in "0123456789abcdef"
                                               for c in artifact_digest.lower()):
            raise GovernanceError("artifact_digest must be a SHA-256 hex digest")
        decisions = self.ledger.find("decision.finalized", proposal_id)
        if not decisions or decisions[-1]["payload"]["status"] != "approved":
            raise GovernanceError("verified approval event is missing")
        decision_hash = decisions[-1]["event_hash"]
        body = {"proposal_id": proposal_id, "decision_event_hash": decision_hash,
                "coordinator": coordinator, "artifact_digest": artifact_digest.lower(),
                "committed_at": utc_now()}
        receipt = CommitReceipt(**body, receipt_hash=sha256_text(canonical_json(body)))
        self.ledger.append("coordinator.committed", {"receipt": receipt.to_dict()})
        self._receipts[proposal_id] = receipt
        self._statuses[proposal_id] = ProposalStatus.COMMITTED
        return receipt

    def verify_commit_receipt(self, receipt):
        body = {"proposal_id": receipt.proposal_id,
                "decision_event_hash": receipt.decision_event_hash,
                "coordinator": receipt.coordinator, "artifact_digest": receipt.artifact_digest,
                "committed_at": receipt.committed_at}
        decisions = self.ledger.find("decision.finalized", receipt.proposal_id)
        commits = self.ledger.find("coordinator.committed", receipt.proposal_id)
        return bool(sha256_text(canonical_json(body)) == receipt.receipt_hash
                    and decisions and commits
                    and decisions[-1]["event_hash"] == receipt.decision_event_hash
                    and commits[-1]["payload"]["receipt"] == receipt.to_dict())

    def status(self, proposal_id):
        if proposal_id not in self._statuses:
            raise GovernanceError("unknown proposal")
        return self._statuses[proposal_id]

    def votes(self, proposal_id):
        if proposal_id not in self._votes:
            raise GovernanceError("unknown proposal")
        return tuple(self._votes[proposal_id].values())

    def receipt(self, proposal_id):
        return self._receipts.get(proposal_id)
