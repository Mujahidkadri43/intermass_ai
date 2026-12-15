# Intermass AI v4.0.0 — Production Deployment & Operations Guide

## 1. Recommended Production Hosting Architecture

For **Intermass Engineering & Contracting LLC** (`ai.intermass.ae`), **Render (Starter Web Service + Persistent Disk)** paired with **Cloudflare DNS/WAF** is the recommended immediate production platform, with **Google Cloud Run + Cloud SQL** as the long-term enterprise scale-up option if employee concurrency exceeds 150+ active users.

- **Why Render Starter + Persistent Disk (~$7/mo + $2.50/mo 10 GB disk):**
  - Native Python/FastAPI runtime (zero cold starts, no 10-second serverless timeouts, supports background 15-minute Google Drive/OneDrive auto-sync).
  - Persistent disk preserves SQLite (`data/intermass.db` — users, encrypted API keys, private conversations, and usage logs) across every deployment.
  - Native GitHub CI/CD auto-deploy, Pull Request preview environments, one-click instant rollbacks, free automatic Let's Encrypt SSL, and SOC 2 Type II / ISO 27001 compliance.
- **Why NOT Vercel, Netlify, or Cloudflare Workers as the primary backend:**
  - All three are serverless/edge-first runtimes with strict execution timeouts, no persistent SQLite filesystem, and no native long-running Python FastAPI + `pypdf` background sync loops.

---

## 2. Publishing `ai.intermass.ae` (Custom Domain + SSL)

1. Push the updated v4.0.0 code to your private GitHub repository (`Mujahidkadri43/intermass_ai`).
2. In **Render Dashboard**, open your Web Service (upgrade from Free to **Starter** so the app never sleeps and attach a **10 GB Persistent Disk** mounted at `/opt/render/project/src/data`).
3. Set Environment Variables in **Render → Environment**:
   - `PUBLIC_BASE_URL=https://ai.intermass.ae`
   - `AUTH_SECRET` (32+ random characters)
   - `SECRET_ENCRYPTION_KEY` (separate 32+ random characters for encrypting stored API keys)
   - `ADMIN_EMAILS=mujahid@intermass.ae` (comma-separated admin list)
   - `OPENROUTER_API_KEY` (your OpenRouter key — can also be added/rotated in Admin Settings UI)
4. Go to **Render → Settings → Custom Domains** and click **Add Custom Domain** → enter `ai.intermass.ae`.
5. In your Intermass DNS provider (Cloudflare / GoDaddy / Microsoft 365 DNS), add the DNS record Render displays:
   - **Type:** `CNAME`
   - **Name:** `ai`
   - **Target:** `<your-service>.onrender.com`
   - **Proxy / TTL:** Auto (if using Cloudflare, set DNS-only during initial SSL verification, then optionally enable Proxied + Full Strict SSL).
6. Click **Verify** in Render. Render automatically provisions and renews the TLS/SSL certificate for `https://ai.intermass.ae`.
7. If Microsoft 365 SSO is enabled, add `https://ai.intermass.ae/auth/microsoft/callback` as a Redirect URI in **Microsoft Entra ID → App Registrations → Authentication**.

---

## 3. Separate Environments, CI/CD & Rollbacks

- **Branch Strategy:**
  - `dev` → Local development (`uvicorn app.main:app --reload`)
  - `staging` → Optional second Render Web Service (`staging-ai.intermass.ae`) for testing updates with IT/BIM leads before company-wide rollout.
  - `main` → Production (`ai.intermass.ae`), protected via GitHub Pull Request reviews; Render auto-deploys on merge.
- **Instant Rollback:**
  - In **Render → Events / Deploys**, click **Rollback to this deploy** on any previous working build to restore production in under 60 seconds.

---

## 4. Managing AI Providers & Confidential Document Safety

1. Sign in as an authorized administrator (`ADMIN_EMAILS` or first registered `@intermass.ae` account).
2. Click **Admin Settings** in the bottom-left sidebar (`Settings → Admin Settings → AI API Management`).
3. **OpenRouter Permanent Default:** OpenRouter is seeded as the global default (`openrouter/free`). All employee sessions, browser refreshes, and new chats automatically start on OpenRouter.
4. **Adding Backup Providers:** Edit or add Google Gemini, Groq, Cloudflare Workers AI, NVIDIA NIM, Cerebras, custom OpenAI-compatible endpoints, or self-hosted Ollama/vLLM, then click **Test Connection** to verify live connectivity.
5. **Fallback & Privacy Tab:**
   - Enable **Automatic Provider Fallback** and set priority order (e.g., `openrouter, gemini, groq`).
   - Enable **Strict Confidential Document Guard** to ensure attached company documents are never sent to unapproved free-tier providers.
   - Set a **Monthly Spending Alert Budget (USD)** to receive dashboard warnings when estimated spend approaches your threshold.
6. **Key Rotation:** Click **Edit / Rotate Key** on any provider, paste the new key, save, click **Test Connection**, and revoke the old key in the provider's console.
