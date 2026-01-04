import subprocess
import tempfile
import os


def generate_report_with_llava(
    image_path: str,
    patient_context: str,
    routing_summary: str,
    model: str = "llava:7b",
) -> str:
    """
    Windows-safe Ollama call using file-based image input.
    Avoids command-length limits.
    """

    prompt = f"""You are a radiology assistant.
Write a concise, professional radiology-style report.

Patient Context:
{patient_context}

Automated Analysis Summary:
{routing_summary}

Guidelines:
- Use cautious, clinical language
- Do not claim diagnostic certainty
- State that results are AI-assisted
"""

    # Ollama accepts image path directly
    proc = subprocess.run(
        ["ollama", "run", model, prompt, image_path],
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )


    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip())

    return proc.stdout.strip()
