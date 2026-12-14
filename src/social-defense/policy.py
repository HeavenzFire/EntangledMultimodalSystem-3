"""Human escalation policy; no notifications or actions are sent autonomously."""
from dataclasses import dataclass
from .models import Analysis
@dataclass(frozen=True,slots=True)
class Escalation:
    required: bool
    owner: str|None
    reason: str
    approval_required: bool=True
def route_to_human(analysis:Analysis,*,incident_owner:str="Zach")->Escalation:
    if not analysis.escalation_required: return Escalation(False,None,"Below escalation threshold.")
    return Escalation(True,incident_owner,f"{analysis.level.value} risk / score {analysis.score}; human verification required.")
