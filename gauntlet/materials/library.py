from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path


def _data_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "data"  # pyinstaller unpacks data here
    return Path(__file__).resolve().parents[2] / "data"


_DATA_DIR = _data_dir()
_DEFAULT_MATERIALS_FILE = _DATA_DIR / "materials.json"


@dataclass(frozen=True)
class Material:
    name: str
    density: float
    yield_strength: float
    ultimate_strength: float
    youngs_modulus: float
    category: str = "metal"
    source: str = ""
    note: str = ""


    @property
    def yield_pa(self) -> float:
        return self.yield_strength * 1.0e6

    @property
    def ultimate_pa(self) -> float:
        return self.ultimate_strength * 1.0e6

    @property
    def youngs_pa(self) -> float:
        return self.youngs_modulus * 1.0e9

    @classmethod
    def from_dict(cls, d: dict) -> Material:
        return cls(
            name=d["name"],
            density=float(d["density"]),
            yield_strength=float(d["yield_strength"]),
            ultimate_strength=float(d["ultimate_strength"]),
            youngs_modulus=float(d["youngs_modulus"]),
            category=d.get("category", "metal"),  # category=d['category'],
            source=d.get("source", ""),  #old json files wont have these
            note=d.get("note", ""),
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "density": self.density,
            "yield_strength": self.yield_strength,
            "ultimate_strength": self.ultimate_strength,
            "youngs_modulus": self.youngs_modulus,
            "category": self.category,
            "source": self.source,
            "note": self.note,
        }



class MaterialLibrary:
    def __init__(self, materials: list[Material] | None = None):
        self._materials: dict[str, Material] = {}
        for m in materials or []:
            self.add(m)

    def add(self, material: Material) -> None:
        self._materials[material.name] = material

    def get(self, name: str) -> Material:
        try:
            return self._materials[name]
        except KeyError as e:
            raise KeyError(f"No material named {name!r} in library") from e

    def names(self) -> list[str]:
        return list(self._materials.keys())


    def __len__(self) -> int:
        return len(self._materials)

    def __iter__(self):
        return iter(self._materials.values())

    def __contains__(self, name: object) -> bool:
        return name in self._materials


    def save(self, path: str | Path) -> None:
        payload = {"materials": [m.to_dict() for m in self]}
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


    @classmethod
    def from_file(cls, path: str | Path) -> MaterialLibrary:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Material.from_dict(d) for d in raw["materials"]])



def load_default_library() -> MaterialLibrary:
    return MaterialLibrary.from_file(_DEFAULT_MATERIALS_FILE)
