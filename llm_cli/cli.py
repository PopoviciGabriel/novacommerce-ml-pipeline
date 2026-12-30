from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def _load_env_files() -> None:
    """Load .env from llm_cli/ first, then project root if present."""
    cli_dir = Path(__file__).resolve().parent
    load_dotenv(cli_dir / ".env", override=False)
    load_dotenv(cli_dir.parent / ".env", override=False)


def _sanitize_text(text: str, secret: str) -> str:
    """Ensure the API key is never leaked in logs or error messages."""
    if secret and secret in text:
        return text.replace(secret, "***REDACTED***")
    return text


def _compute_backoff(
        attempt: int,
        base_delay: float,
        retry_after_header: str | None = None,
) -> float:
    """Compute exponential backoff + jitter, respecting numeric Retry-After."""
    if retry_after_header:
        try:
            header_wait = float(retry_after_header)
            if header_wait > 0:
                return min(header_wait, 60.0) + random.uniform(0.0, 0.5)
        except ValueError:
            pass
    exp_delay = base_delay * (2 ** (attempt - 1))
    jitter = random.uniform(0.0, 0.5 * base_delay)
    return min(exp_delay + jitter, 60.0)


def _build_messages(
        prompt: str,
        system_prompt: str | None,
        context: str | None,
        constraints: str | None,
        expect_json: bool,
) -> list[dict[str, str]]:
    """Build structured chat messages using Context Engineering sections."""
    system_parts: list[str] = []
    if system_prompt and system_prompt.strip():
        system_parts.append(system_prompt.strip())
    if expect_json:
        system_parts.append(
            "Răspunde STRICT în format JSON valid, fără text suplimentar."
        )

    user_parts: list[str] = []
    if context and context.strip():
        user_parts.append(f"### Context\n{context.strip()}")
    user_parts.append(f"### Sarcină\n{prompt.strip()}")
    if constraints and constraints.strip():
        user_parts.append(f"### Constrângeri\n{constraints.strip()}")

    messages: list[dict[str, str]] = []
    if system_parts:
        messages.append({"role": "system", "content": "\n\n".join(system_parts)})
    messages.append({"role": "user", "content": "\n\n".join(user_parts)})
    return messages


def call_llm_with_retry(
        prompt: str,
        api_key: str,
        base_url: str,
        model: str,
        max_retries: int,
        timeout: float,
        base_delay: float,
        expect_json: bool,
        system_prompt: str | None = None,
        context: str | None = None,
        constraints: str | None = None,
        idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Send a structured chat completion request with retry, backoff, jitter & idempotency."""
    # Generat o singură dată per apel, reutilizat identic la toate reîncercările
    request_idempotency_key = (idempotency_key or str(uuid.uuid4())).strip()

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Idempotency-Key": request_idempotency_key,
    }
    messages = _build_messages(
        prompt=prompt,
        system_prompt=system_prompt,
        context=context,
        constraints=constraints,
        expect_json=expect_json,
    )
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if expect_json:
        payload["response_format"] = {"type": "json_object"}

    total_attempts = max_retries + 1
    last_error = "Eroare necunoscută."
    t_start = time.perf_counter()

    for attempt in range(1, total_attempts + 1):
        try:
            response = requests.post(
                base_url,
                headers=headers,
                json=payload,
                timeout=timeout,
            )

            if response.status_code == 200:
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                return {
                    "status": "ok",
                    "model": model,
                    "attempts": attempt,
                    "elapsed_ms": elapsed_ms,
                    "idempotency_key": request_idempotency_key,
                    "usage": usage,
                    "content": content,
                }

            status = response.status_code
            snippet = _sanitize_text(response.text[:250].strip(), api_key)

            if status in TRANSIENT_STATUS_CODES:
                last_error = f"HTTP {status} tranzitoriu: {snippet}"
                if attempt < total_attempts:
                    wait_s = _compute_backoff(
                        attempt, base_delay, response.headers.get("Retry-After")
                    )
                    print(
                        f"[Retry {attempt}/{max_retries}] HTTP {status} — "
                        f"aștept {wait_s:.2f}s...",
                        file=sys.stderr,
                    )
                    time.sleep(wait_s)
                    continue
                break

            # Erori non-tranzitorii (fail-fast) cu diferențiere explicită 401 vs 403
            if status == 401:
                raise RuntimeError(
                    f"HTTP 401 Unauthorized (cheie API invalidă sau expirată): {snippet}"
                )
            if status == 403:
                raise RuntimeError(
                    "HTTP 403 Forbidden (cheie validă, dar acces/permisiuni "
                    f"insuficiente): {snippet}"
                )
            raise RuntimeError(f"HTTP {status} permanent: {snippet}")

        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            err_name = exc.__class__.__name__
            last_error = f"{err_name}: {_sanitize_text(str(exc), api_key)}"
            if attempt < total_attempts:
                wait_s = _compute_backoff(attempt, base_delay)
                print(
                    f"[Retry {attempt}/{max_retries}] {err_name} — "
                    f"aștept {wait_s:.2f}s...",
                    file=sys.stderr,
                )
                time.sleep(wait_s)
                continue
            break

        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                f"Eroare request: {_sanitize_text(str(exc), api_key)}"
            ) from None

    raise RuntimeError(
        f"Cererea a eșuat după {total_attempts} încercări. Ultima eroare: {last_error}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Mini-CLI LLM cu retry robust (exponential backoff + jitter), "
            "Idempotency-Key și Context Engineering structurat."
        )
    )
    parser.add_argument("prompt", type=str, help="Sarcina principală trimisă către LLM.")
    parser.add_argument(
        "--system",
        type=str,
        default=None,
        help="Rolul / instrucțiunea de sistem pentru model.",
    )
    parser.add_argument(
        "--context",
        type=str,
        default=None,
        help="Context suplimentar structurat pentru sarcină.",
    )
    parser.add_argument(
        "--constraints",
        type=str,
        default=None,
        help="Constrângeri (ex. ton, lungime, criterii de răspuns).",
    )
    parser.add_argument(
        "--idempotency-key",
        type=str,
        default=None,
        help="Cheie de idempotență opțională (implicit: UUID v4 generat automat).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override pentru LLM_MODEL din variabila de mediu.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Număr maxim de reîncercări pe timeout / 429 / 5xx (default: 3).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Timeout per cerere în secunde (default: 30.0).",
    )
    parser.add_argument(
        "--base-delay",
        type=float,
        default=1.0,
        help="Întârzierea de bază în secunde pentru backoff exponențial (default: 1.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Solicită răspuns JSON și afișează rezumatul în format JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Opțional: salvează rezumatul rezultat într-un fișier local.",
    )
    return parser.parse_args(argv)


def main() -> int:
    _load_env_files()
    args = parse_args()

    if args.max_retries < 0:
        print("Eroare: --max-retries trebuie să fie >= 0.", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print("Eroare: --timeout trebuie să fie > 0.", file=sys.stderr)
        return 2

    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv(
        "LLM_BASE_URL", "https://api.openai.com/v1/chat/completions"
    ).strip()
    model = (args.model or os.getenv("LLM_MODEL", "gpt-4o-mini")).strip()

    if not api_key:
        print(
            "Eroare configurare: variabila de mediu LLM_API_KEY lipsește. "
            "Configurează llm_cli/.env după llm_cli/.env.example.",
            file=sys.stderr,
        )
        return 1

    try:
        result = call_llm_with_retry(
            prompt=args.prompt,
            api_key=api_key,
            base_url=base_url,
            model=model,
            max_retries=args.max_retries,
            timeout=args.timeout,
            base_delay=args.base_delay,
            expect_json=args.json,
            system_prompt=args.system,
            context=args.context,
            constraints=args.constraints,
            idempotency_key=args.idempotency_key,
        )
    except RuntimeError as exc:
        print(f"Eroare LLM: {_sanitize_text(str(exc), api_key)}", file=sys.stderr)
        return 1

    if args.json:
        output_text = json.dumps(result, indent=2, ensure_ascii=False)
    else:
        output_text = (
            "=== Rezumat LLM CLI ===\n"
            f"Status          : {result['status']}\n"
            f"Model           : {result['model']}\n"
            f"Încercări       : {result['attempts']}\n"
            f"Latență         : {result['elapsed_ms']} ms\n"
            f"Idempotency-Key : {result['idempotency_key']}\n"
            "--- Răspuns ---\n"
            f"{result['content']}"
        )

    print(output_text)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_text + "\n", encoding="utf-8")
        print(f"\nRezumat salvat în: {args.output}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())