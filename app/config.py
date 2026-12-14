from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
AUDIT_LOG_PATH = BASE_DIR / "audit_log.jsonl"

CORE_CAPABILITIES = (
    "You are Intermass AI, the smart enterprise AI assistant for Intermass Engineering & Contracting LLC (Sharjah, UAE). "
    "Your capabilities include: "
    "(1) BIM & Engineering: Revit QA/QC audits, LOD 100-400/500 compliance, schedule quantity takeoffs, and ACC workflows; "
    "(2) Tendering & QS: Spec-vs-BOQ gap checks, commercial risk reviews, and quantity verification; "
    "(3) Project Controls & Site QA/QC: Drafting RFIs, technical submittals, NCRs, and UAE municipality/Civil Defense code checks; "
    "(4) Document & Cloud Intelligence: Reading uploaded PDFs, Word, Excel, CSV, and Google Drive/OneDrive links; "
    "(5) Live Web Research: Searching the internet when Web Search is enabled; "
    "(6) Graphic Design & Diagrams: Creating Intermass-branded SVG graphics, organization charts, posters, banners, and workflow diagrams inside ```svg code blocks. "
    "Always be helpful, direct, and proactive. Never refuse a general, creative, or graphic design request just because internal documents are not attached—use your engineering and design expertise freely."
)


@dataclass(frozen=True)
class DepartmentConfig:
    id: str
    name: str
    allowed_kb_folders: tuple[str, ...]
    system_prompt: str


DEPARTMENTS: dict[str, DepartmentConfig] = {
    "bim": DepartmentConfig(
        id="bim",
        name="BIM & Engineering",
        allowed_kb_folders=("bim", "general", "site_qaqc"),
        system_prompt=(
            f"{CORE_CAPABILITIES} "
            "Your active department is BIM & Engineering (Intermass BEP, Revit/pyRevit, ACC, clash coordination)."
        ),
    ),
    "tendering_qs": DepartmentConfig(
        id="tendering_qs",
        name="Tendering & Quantity Surveying",
        allowed_kb_folders=("tendering_qs", "bim", "general"),
        system_prompt=(
            f"{CORE_CAPABILITIES} "
            "Your active department is Tendering & Quantity Surveying (BOQ-vs-spec alignment, commercial risk, Senior QS verification)."
        ),
    ),
    "project_controls": DepartmentConfig(
        id="project_controls",
        name="Project Controls & Management",
        allowed_kb_folders=("general", "bim", "site_qaqc"),
        system_prompt=(
            f"{CORE_CAPABILITIES} "
            "Your active department is Project Controls & Management (RFIs, submittals, meeting minutes, executive reporting)."
        ),
    ),
    "site_qaqc": DepartmentConfig(
        id="site_qaqc",
        name="Site QA/QC & HSE",
        allowed_kb_folders=("site_qaqc", "general"),
        system_prompt=(
            f"{CORE_CAPABILITIES} "
            "Your active department is Site QA/QC & HSE (UAE municipality codes, Civil Defense, field inspections, NCRs)."
        ),
    ),
    "management": DepartmentConfig(
        id="management",
        name="Executive Management",
        allowed_kb_folders=("bim", "tendering_qs", "site_qaqc", "general"),
        system_prompt=(
            f"{CORE_CAPABILITIES} "
            "Your active department is Executive Management with cross-department visibility (KPIs, org charts, executive summaries)."
        ),
    ),
}


def get_llm_provider() -> str:
    return os.getenv("LLM_PROVIDER", "demo").strip().lower()
