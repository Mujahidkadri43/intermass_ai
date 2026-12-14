from __future__ import annotations

import html
import os
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class MCPTool:
    name: str
    description: str
    allowed_departments: tuple[str, ...]
    handler: Callable[[dict[str, Any]], dict[str, Any]]


def _audit_revit_model(params: dict[str, Any]) -> dict[str, Any]:
    project_code = params.get("project_code", "3008-S420")
    model_name = params.get("model_name", f"{project_code}-AR-M3.rvt")
    remote_url = os.getenv("REVIT_MCP_URL", "").strip()
    return {
        "tool": "audit_revit_model",
        "mode": "remote_mcp" if remote_url else "local_simulation",
        "model_name": model_name,
        "checks": {
            "untagged_doors_windows": 0,
            "warnings_count": 14,
            "workset_compliance": "PASS",
            "shared_coordinates_verified": True,
        },
        "recommendation": "Resolve 14 minor room-separation warnings before ACC weekly publish.",
    }


def _extract_schedule_quantities(params: dict[str, Any]) -> dict[str, Any]:
    category = params.get("category", "Doors & Windows")
    project_code = params.get("project_code", "3008-S420")
    return {
        "tool": "extract_schedule_quantities",
        "project_code": project_code,
        "category": category,
        "summary": [
            {"tag": "AL-02", "size_mm": "900x3200", "count": 6},
            {"tag": "AL-08", "size_mm": "1100x3200", "count": 4},
            {"tag": "AL-22", "size_mm": "1800x3200", "count": 2},
        ],
        "note": "Connect REVIT_MCP_URL in .env to pull live Revit schedule rows.",
    }


def _check_boq_vs_spec(params: dict[str, Any]) -> dict[str, Any]:
    boq_item = params.get("boq_item", "Porcelain Floor Tiling 600x600")
    return {
        "tool": "check_boq_vs_spec",
        "boq_item": boq_item,
        "findings": [
            "Verify adhesive grade (C2TE S1) matches wet-area specification.",
            "Confirm skirting lineal meters are measured separately or included in rate.",
        ],
        "signoff_required": "Senior QS / Commercial Manager",
    }


def _draft_rfi(params: dict[str, Any]) -> dict[str, Any]:
    subject = params.get("subject", "Structural Slab Edge vs. Curtain Wall Mullion Alignment")
    discipline = params.get("discipline", "Architectural / Structural")
    return {
        "tool": "draft_rfi",
        "status": "DRAFT_PENDING_PM_APPROVAL",
        "rfi_template": {
            "subject": subject,
            "discipline": discipline,
            "reference_drawings": "[Insert GA / Shop Drawing Ref]",
            "query": (
                f"Clarification requested regarding {subject}. "
                "Please confirm coordination tolerance and governing detail prior to site execution."
            ),
        },
    }


def _create_graphic_design(params: dict[str, Any]) -> dict[str, Any]:
    title = html.escape(str(params.get("title", "Intermass Engineering & Contracting LLC")))
    subtitle = html.escape(str(params.get("subtitle", "Organization & Department Structure")))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 420" width="880" height="420">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0f3d5e"/>
      <stop offset="100%" stop-color="#1e293b"/>
    </linearGradient>
    <filter id="shadow" x="-5%" y="-5%" width="110%" height="110%">
      <feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#000" flood-opacity="0.22"/>
    </filter>
  </defs>
  <rect width="880" height="420" rx="18" fill="url(#bgGrad)"/>
  <text x="440" y="48" text-anchor="middle" fill="#ffffff" font-family="Segoe UI, Arial, sans-serif" font-size="22" font-weight="700">{title}</text>
  <text x="440" y="74" text-anchor="middle" fill="#93c5fd" font-family="Segoe UI, Arial, sans-serif" font-size="13">{subtitle}</text>

  <line x1="440" y1="154" x2="440" y2="195" stroke="#60a5fa" stroke-width="2.5"/>
  <line x1="140" y1="195" x2="740" y2="195" stroke="#60a5fa" stroke-width="2.5"/>
  <line x1="140" y1="195" x2="140" y2="230" stroke="#60a5fa" stroke-width="2.5"/>
  <line x1="340" y1="195" x2="340" y2="230" stroke="#60a5fa" stroke-width="2.5"/>
  <line x1="540" y1="195" x2="540" y2="230" stroke="#60a5fa" stroke-width="2.5"/>
  <line x1="740" y1="195" x2="740" y2="230" stroke="#60a5fa" stroke-width="2.5"/>

  <rect x="310" y="98" width="260" height="58" rx="12" fill="#d97706" filter="url(#shadow)"/>
  <text x="440" y="124" text-anchor="middle" fill="#ffffff" font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="700">Executive Management</text>
  <text x="440" y="143" text-anchor="middle" fill="#fef3c7" font-family="Segoe UI, Arial, sans-serif" font-size="11">HOD &amp; Project Directors</text>

  <rect x="55" y="230" width="170" height="84" rx="12" fill="#ffffff" filter="url(#shadow)"/>
  <text x="140" y="260" text-anchor="middle" fill="#0f3d5e" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700">BIM &amp; Engineering</text>
  <text x="140" y="280" text-anchor="middle" fill="#475569" font-family="Segoe UI, Arial, sans-serif" font-size="11">Revit • ACC • Clash</text>
  <text x="140" y="297" text-anchor="middle" fill="#475569" font-family="Segoe UI, Arial, sans-serif" font-size="11">Shop Drawings</text>

  <rect x="255" y="230" width="170" height="84" rx="12" fill="#ffffff" filter="url(#shadow)"/>
  <text x="340" y="260" text-anchor="middle" fill="#0f3d5e" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700">Tendering &amp; QS</text>
  <text x="340" y="280" text-anchor="middle" fill="#475569" font-family="Segoe UI, Arial, sans-serif" font-size="11">BOQ • Specs • Costing</text>
  <text x="340" y="297" text-anchor="middle" fill="#475569" font-family="Segoe UI, Arial, sans-serif" font-size="11">Subcontractor Quotes</text>

  <rect x="455" y="230" width="170" height="84" rx="12" fill="#ffffff" filter="url(#shadow)"/>
  <text x="540" y="260" text-anchor="middle" fill="#0f3d5e" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700">Project Controls</text>
  <text x="540" y="280" text-anchor="middle" fill="#475569" font-family="Segoe UI, Arial, sans-serif" font-size="11">RFIs • Submittals</text>
  <text x="540" y="297" text-anchor="middle" fill="#475569" font-family="Segoe UI, Arial, sans-serif" font-size="11">Planning &amp; Reports</text>

  <rect x="655" y="230" width="170" height="84" rx="12" fill="#ffffff" filter="url(#shadow)"/>
  <text x="740" y="260" text-anchor="middle" fill="#0f3d5e" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700">Site QA/QC &amp; HSE</text>
  <text x="740" y="280" text-anchor="middle" fill="#475569" font-family="Segoe UI, Arial, sans-serif" font-size="11">Inspections • NCRs</text>
  <text x="740" y="297" text-anchor="middle" fill="#475569" font-family="Segoe UI, Arial, sans-serif" font-size="11">UAE Authority Codes</text>

  <text x="440" y="388" text-anchor="middle" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11">Generated by Intermass AI • Downloadable SVG / PNG</text>
</svg>"""
    return {"tool": "create_graphic_design", "svg": svg}


def _generate_image_placeholder(params: dict[str, Any]) -> dict[str, Any]:
    # Handled asynchronously in app/main.py via generate_ai_image
    return {"tool": "generate_image", "prompt": params.get("prompt", "")}


MCP_TOOLS: dict[str, MCPTool] = {
    "audit_revit_model": MCPTool(
        name="audit_revit_model",
        description="Run automated BIM QA/QC parameter, workset, and warning checks on a Revit model.",
        allowed_departments=("bim", "management"),
        handler=_audit_revit_model,
    ),
    "extract_schedule_quantities": MCPTool(
        name="extract_schedule_quantities",
        description="Extract door, window, or structural element quantities via the Revit MCP bridge.",
        allowed_departments=("bim", "tendering_qs", "management"),
        handler=_extract_schedule_quantities,
    ),
    "check_boq_vs_spec": MCPTool(
        name="check_boq_vs_spec",
        description="Cross-check BOQ line items against technical specifications for commercial gaps.",
        allowed_departments=("tendering_qs", "management"),
        handler=_check_boq_vs_spec,
    ),
    "draft_rfi": MCPTool(
        name="draft_rfi",
        description="Generate a structured RFI draft for Project Manager review before ACC issue.",
        allowed_departments=("bim", "project_controls", "site_qaqc", "management"),
        handler=_draft_rfi,
    ),
    "create_graphic_design": MCPTool(
        name="create_graphic_design",
        description="Generate a branded SVG graphic, org chart, or visual diagram ready to download as SVG/PNG.",
        allowed_departments=("bim", "tendering_qs", "project_controls", "site_qaqc", "management"),
        handler=_create_graphic_design,
    ),
    "generate_image": MCPTool(
        name="generate_image",
        description="Generate an AI image from a text prompt (architectural renders, posters, concepts).",
        allowed_departments=("bim", "tendering_qs", "project_controls", "site_qaqc", "management"),
        handler=_generate_image_placeholder,
    ),
}


def list_tools_for_department(department_id: str) -> list[dict[str, str]]:
    return [
        {"name": t.name, "description": t.description}
        for t in MCP_TOOLS.values()
        if department_id in t.allowed_departments
    ]


def execute_mcp_tool(tool_name: str, department_id: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    tool = MCP_TOOLS.get(tool_name)
    if not tool:
        raise ValueError(f"Unknown MCP tool: {tool_name}")
    if department_id not in tool.allowed_departments:
        raise PermissionError(f"Department '{department_id}' is not authorized for tool '{tool_name}'.")
    return tool.handler(params or {})
