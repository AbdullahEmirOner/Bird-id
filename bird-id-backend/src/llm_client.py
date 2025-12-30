# src/llm_client.py
import os, json
import httpx
from .config import settings

PROMPT_TMPL = (
    "Return ONLY valid JSON with keys: common_name, scientific_name, description, "
    "habitat, diet, conservation_status, fun_fact, sources (list of URLs). "
    "Species: {name}."
)

def _fallback(species: str, msg: str) -> dict:
    return {
        "common_name": species,
        "scientific_name": "",
        "description": f"Information card for {species}. ({msg})",
        "habitat": "",
        "diet": "",
        "conservation_status": "",
        "fun_fact": "",
        "sources": [],
    }

async def build_info_card(species_name: str) -> dict:
    provider = (os.getenv("LLM_PROVIDER", "openrouter") or "").lower()

    try:
        if provider == "gemini":
            url = f"{settings.llm_api_url}?key={settings.llm_api_key}"
            payload = {
                "contents": [{"parts": [{"text": PROMPT_TMPL.format(name=species_name)}]}]
            }
            async with httpx.AsyncClient(timeout=settings.llm_timeout_s) as client:
                r = await client.post(url, json=payload)
                r.raise_for_status()
                data = r.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            headers = {
                "Authorization": f"Bearer {settings.llm_api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": settings.llm_model,
                "messages": [
                    {"role": "system", "content": "You are a bird information expert."},
                    {"role": "user", "content": PROMPT_TMPL.format(name=species_name)},
                ],
                "max_tokens": 250,
                "temperature": 0.4,
            }
            async with httpx.AsyncClient(timeout=settings.llm_timeout_s) as client:
                r = await client.post(settings.llm_api_url, headers=headers, json=payload)
                r.raise_for_status()
                j = r.json()
                text = j["choices"][0]["message"]["content"]

        # JSON parse etmeyi dene; değilse fallback
        try:
            obj = json.loads(text)
            # minimum alanları garantiye al
            obj.setdefault("common_name", species_name)
            obj.setdefault("sources", [])
            return obj
        except Exception:
            return _fallback(species_name, "LLM non-JSON")

    except httpx.HTTPStatusError as e:
        print(f"[llm] HTTP {e.response.status_code}: {e.request.url}")
        return _fallback(species_name, f"HTTP {e.response.status_code}")
    except Exception as e:
        print(f"[llm] error: {e}")
        return _fallback(species_name, "LLM error")
