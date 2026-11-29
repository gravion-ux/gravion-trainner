from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProjectSpec:
    name: str
    role: str
    description: str
    capabilities: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "role": self.role,
            "description": self.description,
            "capabilities": list(self.capabilities),
        }


DEFAULT_PROJECTS: tuple[ProjectSpec, ...] = (
    ProjectSpec(
        name="gravion-ai",
        role="core_ai",
        description="Modular local AI platform with specialist models and modules.",
        capabilities=("chat", "coder", "cyber", "support", "agentic", "website_builder"),
    ),
    ProjectSpec(
        name="rasgulla-ai",
        role="companion_ai",
        description="Local companion AI with intent routing, memory slots and eval-driven seed improvement.",
        capabilities=("companion_memory", "intent_routing", "hacker_help", "eval"),
    ),
    ProjectSpec(
        name="gravion-hacker",
        role="security_ai",
        description="Security assessment and reporting project used as the cyber capability reference.",
        capabilities=("security_assessment", "correlation", "reporting"),
    ),
    ProjectSpec(
        name="gravion-trainner",
        role="trainer",
        description="Evaluation, mistake-learning, experiment gating and parameter accounting for the Gravion projects.",
        capabilities=("evaluation", "mistake_learning", "experiment_gate", "parameter_accounting"),
    ),
)


def project_registry() -> list[dict[str, object]]:
    """Return the Gravion projects the trainer can evaluate and improve."""
    return [project.to_dict() for project in DEFAULT_PROJECTS]
