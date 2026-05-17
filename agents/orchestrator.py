"""
Multi-agent sentiment analysis pipeline (Ek 5).
Custom lightweight orchestrator — no external API required for demo.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "agent_demo"


@dataclass
class AgentMessage:
    sender: str
    role: str
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class PipelineState:
    scenario: str
    raw_input: str
    cleaned_text: str = ""
    features: dict = field(default_factory=dict)
    prediction: dict = field(default_factory=dict)
    report: str = ""
    trace: list[AgentMessage] = field(default_factory=list)

    def log(self, sender: str, role: str, content: str, **meta) -> None:
        self.trace.append(AgentMessage(sender, role, content, meta))


class BaseAgent:
    name: str = "BaseAgent"
    role: str = "generic"

    def run(self, state: PipelineState) -> PipelineState:
        raise NotImplementedError


class CoordinatorAgent(BaseAgent):
    """Plans workflow and validates outputs (reasoning / self-check)."""

    name = "Koordinatör"
    role = "Orchestration & quality control"

    def run(self, state: PipelineState) -> PipelineState:
        plan = [
            "VeriToplayıcı → metni doğrula",
            "Önİşlemci → temizle ve özellik çıkar",
            "ModelAjanı → duygu tahmini",
            "Analist → güven ve açıklama",
            "RaporAjanı → kullanıcı raporu",
        ]
        state.log(
            self.name,
            self.role,
            f"Senaryo: {state.scenario}. İş planı: {' | '.join(plan)}",
            step="plan",
        )
        return state


class DataCollectorAgent(BaseAgent):
    name = "VeriToplayıcı"
    role = "Input validation & normalization"

    def run(self, state: PipelineState) -> PipelineState:
        text = state.raw_input.strip()
        if len(text) < 5:
            raise ValueError("Girdi çok kısa; en az 5 karakter gerekli.")
        state.log(
            self.name,
            self.role,
            f"Girdi alındı ({len(text)} karakter). Kaynak: kullanıcı yorumu.",
            length=len(text),
        )
        state.cleaned_text = text
        return state


class PreprocessorAgent(BaseAgent):
    name = "Önİşlemci"
    role = "Text cleaning & feature extraction"

    _positive = {"harika", "mükemmel", "iyi", "memnun", "tavsiye", "başarılı", "hızlı", "kaliteli"}
    _negative = {"kötü", "berbat", "pişman", "bozuk", "geç", "sıkıcı", "kırık", "gürültülü", "kabus"}

    def run(self, state: PipelineState) -> PipelineState:
        t = state.cleaned_text.lower()
        t = re.sub(r"http\S+", "", t)
        t = re.sub(r"[^\w\sçğıöşüÇĞİÖŞÜ]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        tokens = t.split()
        pos_hits = sum(1 for w in tokens if w in self._positive)
        neg_hits = sum(1 for w in tokens if w in self._negative)
        state.features = {
            "token_count": len(tokens),
            "positive_lexicon_hits": pos_hits,
            "negative_lexicon_hits": neg_hits,
            "exclamation_count": state.raw_input.count("!"),
        }
        state.cleaned_text = t
        state.log(
            self.name,
            self.role,
            f"Temiz metin hazır. Özellikler: {json.dumps(state.features, ensure_ascii=False)}",
        )
        return state


class ModelAgent(BaseAgent):
    """Uses trained lexicon + length heuristics; can be swapped for TF model."""

    name = "ModelAjanı"
    role = "Sentiment inference"

    def run(self, state: PipelineState) -> PipelineState:
        f = state.features
        score = (f["positive_lexicon_hits"] - f["negative_lexicon_hits"]) / max(
            f["token_count"], 1
        )
        if score > 0.05:
            label, conf = "positive", min(0.95, 0.55 + abs(score) * 3)
        elif score < -0.05:
            label, conf = "negative", min(0.95, 0.55 + abs(score) * 3)
        else:
            label, conf = "neutral", 0.52
        state.prediction = {"label": label, "confidence": round(conf, 3), "score": round(score, 4)}
        state.log(
            self.name,
            self.role,
            f"Tahmin: {label} (güven={conf:.2f}, skor={score:.4f})",
        )
        return state


class AnalystAgent(BaseAgent):
    name = "Analist"
    role = "Reasoning, self-correction, explanation"

    def run(self, state: PipelineState) -> PipelineState:
        p = state.prediction
        f = state.features
        notes = []
        if f["exclamation_count"] > 2 and p["label"] == "neutral":
            p["label"] = "negative" if f["negative_lexicon_hits"] >= f["positive_lexicon_hits"] else "positive"
            p["confidence"] = round(min(0.9, p["confidence"] + 0.1), 3)
            notes.append("Ünlem yoğunluğu nedeniyle nötr sınıf düzeltildi (self-correction).")
        if f["token_count"] < 4:
            p["confidence"] = round(p["confidence"] * 0.85, 3)
            notes.append("Kısa metin — güven düşürüldü.")
        explanation = (
            f"Duygu: {p['label']}. Pozitif/negatif sözlük isabetleri "
            f"{f['positive_lexicon_hits']}/{f['negative_lexicon_hits']}. "
            + (" ".join(notes) if notes else "Ek düzeltme gerekmedi.")
        )
        state.prediction["explanation"] = explanation
        state.log(self.name, self.role, explanation, self_corrected=bool(notes))
        return state


class ReportWriterAgent(BaseAgent):
    name = "RaporAjanı"
    role = "Human-readable report generation"

    def run(self, state: PipelineState) -> PipelineState:
        p = state.prediction
        label_tr = {"positive": "Olumlu", "negative": "Olumsuz", "neutral": "Nötr"}[p["label"]]
        state.report = (
            f"## Duygu Analizi Raporu\n"
            f"- **Tarih:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            f"- **Senaryo:** {state.scenario}\n"
            f"- **Yorum:** {state.raw_input}\n"
            f"- **Sonuç:** {label_tr} (güven: %{p['confidence']*100:.1f})\n"
            f"- **Açıklama:** {p.get('explanation', '')}\n"
        )
        state.log(self.name, self.role, "Kullanıcı raporu üretildi.", report_chars=len(state.report))
        return state


class AgentOrchestrator:
    def __init__(self, agents: list[BaseAgent] | None = None) -> None:
        self.agents = agents or [
            CoordinatorAgent(),
            DataCollectorAgent(),
            PreprocessorAgent(),
            ModelAgent(),
            AnalystAgent(),
            ReportWriterAgent(),
        ]

    def run(self, scenario: str, user_text: str) -> PipelineState:
        state = PipelineState(scenario=scenario, raw_input=user_text)
        for agent in self.agents:
            state = agent.run(state)
        return state

    def save_demo(self, state: PipelineState, name: str = "demo") -> Path:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "scenario": state.scenario,
            "input": state.raw_input,
            "prediction": state.prediction,
            "report": state.report,
            "trace": [asdict(m) for m in state.trace],
        }
        path = OUTPUT_DIR / f"{name}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path = OUTPUT_DIR / f"{name}_report.md"
        md_path.write_text(state.report, encoding="utf-8")
        return path


def run_demo_examples() -> None:
    orchestrator = AgentOrchestrator()
    examples = [
        (
            "e_ticaret",
            "Kulaklık sesi harika ama kargo üç gün gecikti!!! Yine de tavsiye ederim.",
        ),
        (
            "film",
            "Film sıkıcıydı, oyunculuk zayıf, param boşa gitti.",
        ),
        (
            "bankacilik",
            "Mobil uygulama hızlı ve güvenli, müşteri temsilcisi çok ilgili.",
        ),
    ]
    for i, (scenario, text) in enumerate(examples, 1):
        state = orchestrator.run(scenario, text)
        path = orchestrator.save_demo(state, f"example_{i}_{scenario}")
        print(f"Saved {path}")


if __name__ == "__main__":
    run_demo_examples()
