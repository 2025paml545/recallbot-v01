"""Procedural memory: loads the versioned system prompt and task step lists from skills/ at run time."""
import json
from common import ROOT

SKILLS_DIR = ROOT / "skills"

def load_manifest():
    return json.loads((SKILLS_DIR / "manifest.json").read_text(encoding="utf-8"))

def load_system_prompt():
    return (SKILLS_DIR / load_manifest()["system_prompt"]).read_text(encoding="utf-8")

def load_skill(name):
    return json.loads((SKILLS_DIR / load_manifest()["skills"][name]).read_text(encoding="utf-8"))
