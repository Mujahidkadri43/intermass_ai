# Intermass AI — Private Engineering & Contracting Platform

A private, role-based AI assistant and MCP automation portal built for **Intermass Engineering & Contracting LLC** (Sharjah, UAE).

## Features
- **Zero-Training Enterprise Routing**: Supports Anthropic Claude API, Azure OpenAI (UAE North), local Ollama, and an offline Demo mode.
- **RBAC-Protected Local RAG**: Indexes `.md`, `.txt`, and `.pdf` SOPs, BIM standards, municipality codes, and BOQ checklists with strict department access control (`tendering_qs` commercial data is isolated from general/site roles).
- **MCP Tool Bridge**: Ready-to-extend Model Context Protocol dispatcher for **Autodesk Revit**, **Autodesk Construction Cloud (ACC)**, **BOQ/Spec audits**, and **RFI drafting**.
- **Web Portal**: Clean single-page UI with department switching, source citations, tool execution logs, and live document ingestion.

## Quick Start

1. **Create a virtual environment & install dependencies**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure environment**
   ```bash
   cp .env.example .env
   # Add your ANTHROPIC_API_KEY, AZURE_OPENAI_API_KEY, or OLLAMA_BASE_URL.
   # Leave LLM_PROVIDER=demo to test offline with grounded RAG + MCP tools.
   ```

3. **Run the server**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   Open [http://localhost:8000](http://localhost:8000) in your browser.

4. **Run the verification suite**
   ```bash
   python -m tests.smoke_test
   ```
