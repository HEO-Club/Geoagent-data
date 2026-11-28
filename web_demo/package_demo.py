"""Create a source-only portable ZIP; exclude accounts, env, images and history."""
from pathlib import Path
import argparse
import zipfile
import re

ROOT = Path(__file__).resolve().parents[1]


def package(destination: Path) -> int:
    files = [ROOT / "requirements.txt", ROOT / "canonical_tool_catalog_v2.json", ROOT / "canonical_tool_catalog.json", ROOT / ".env.example"]
    files.append(ROOT / "tool" / "mainland_china.geojson")
    files.append(ROOT / "tool" / "geocode" / "mainland_admin_names.json")
    files.append(ROOT / "tool" / "osm_query" / "overpass_regions.geojson")
    for folder in ["tool", "pipeline"]:
        files.extend(p for p in (ROOT / folder).rglob("*.py") if "__pycache__" not in p.parts)
    for p in (ROOT / "web_demo").rglob("*"):
        if p.is_file() and not any(part in {"node_modules", "test-results", "__pycache__"} for part in p.relative_to(ROOT / "web_demo").parts) and p.suffix in {".md", ".mjs", ".js", ".html", ".css", ".svg", ".json", ".geojson", ".py", ".ps1", ".cmd", ".gitignore"}:
            files.append(p)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {destination}")
    with zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(set(files)):
            name = str(p.relative_to(ROOT)).replace("\\", "/")
            if name == ".env.example":
                # Even a mistakenly edited template must not distribute credentials.
                template = p.read_text(encoding="utf-8")
                clean = re.sub(r"(?im)^(\s*(?:export\s+)?\w*(?:key|token|secret|password)\w*\s*=).*$", r"\1", template)
                archive.writestr(name, clean)
            else:
                archive.write(p, name)
    return len(set(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(f"Packaged {package(args.out)} source files: {args.out}")
