"""Write the OpenAPI schema to docs/openapi.json."""

import json
from pathlib import Path

from rae.api.app import create_app

out = Path(__file__).resolve().parents[1] / "docs" / "openapi.json"
out.write_text(json.dumps(create_app().openapi(), indent=2, ensure_ascii=False) + "\n")
print(f"wrote {out}")
