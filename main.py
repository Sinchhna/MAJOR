from __future__ import annotations

import sys
import time
from dataclasses import dataclass


LLAMA_BASE_MODEL = "meta-llama/Llama-3-8B"


@dataclass
class DomainSpec:
    domain_name: str
    description: str


@dataclass
class SyntheticDataset:
    path: str
    num_examples: int
    preview_samples: list[str]


@dataclass
class LoraAdapterArtifact:
    adapter_id: str
    target_base_model: str
    domain_name: str
    storage_uri: str


@dataclass
class DomainAssistant:
    name: str
    domain_name: str
    adapter_id: str

    def answer(self, question: str) -> str:
        if not self._is_in_domain(question):
            return (
                f"I am specialized for {self.domain_name} and cannot answer this question. "
                "Please ask something within my domain."
            )
        return (
            f"[Simulated {self.domain_name} Assistant]: Based on my specialized training, "
            f"here is a conceptual answer to your question — '{question}'."
        )

    def _is_in_domain(self, text: str) -> bool:
        key = self.domain_name.lower()
        return key in text.lower() or any(w in text.lower() for w in key.split())


def receive_domain_description(argv: list[str]) -> DomainSpec:
    if len(argv) > 1:
        domain = " ".join(argv[1:]).strip()
    else:
        domain = "sustainable architecture"
    print("[1/4] Received domain description…")
    print(f"      Domain: {domain}")
    time.sleep(0.4)
    return DomainSpec(domain_name=domain, description=f"Domain focus: {domain}")


def generate_domain_specific_dataset(spec: DomainSpec) -> SyntheticDataset:
    print("[2/4] Generating domain-specific dataset (simulated)…")
    time.sleep(0.6)
    samples = [
        f"Instruction: Explain {spec.domain_name} principles in simple terms.\n"
        f"Response: [Domain-accurate explanation with examples]",
        f"Instruction: Provide a case study related to {spec.domain_name}.\n"
        f"Response: [Structured case study with outcomes and metrics]",
        f"Instruction: List three common misconceptions in {spec.domain_name}.\n"
        f"Response: [Concise myth-busting list with references]",
    ]
    dataset = SyntheticDataset(
        path=f"artifacts/datasets/{spec.domain_name.replace(' ', '_')}.jsonl",
        num_examples=1500,
        preview_samples=samples,
    )
    print(f"      Wrote: {dataset.path} (simulated)")
    print(f"      Examples: ~{dataset.num_examples} (simulated)")
    time.sleep(0.4)
    return dataset


def simulate_lora_finetuning(spec: DomainSpec, dataset: SyntheticDataset) -> LoraAdapterArtifact:
    print("[3/4] Starting LoRA fine-tuning (simulated)…")
    print("      Command (illustrative):")
    print("      accelerate launch train_lora.py \\")
    print(f"        --base_model {LLAMA_BASE_MODEL} \\")
    print(f"        --train_file {dataset.path} \\")
    print("        --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \\")
    print("        --output_dir artifacts/lora/adapter-001 \\")
    print("        --epochs 3 --lr 2e-4 --batch_size 64")
    for pct in (5, 12, 27, 43, 59, 74, 88, 100):
        time.sleep(0.15)
        print(f"        progress: {pct}%")
    artifact = LoraAdapterArtifact(
        adapter_id="adapter-001",
        target_base_model=LLAMA_BASE_MODEL,
        domain_name=spec.domain_name,
        storage_uri="s3://mock-bucket/lora/adapter-001/",
    )
    print("      LoRA fine-tuning complete (simulated)")
    print(f"      Artifact: {artifact.adapter_id} -> {artifact.storage_uri}")
    time.sleep(0.3)
    return artifact


def export_domain_assistant(spec: DomainSpec, artifact: LoraAdapterArtifact) -> DomainAssistant:
    print("[4/4] Exporting specialized domain assistant (simulated)…")
    assistant = DomainAssistant(
        name=f"{spec.domain_name.title()} Assistant",
        domain_name=spec.domain_name,
        adapter_id=artifact.adapter_id,
    )
    time.sleep(0.2)
    print(f"      Assistant ready: {assistant.name} (domain-restricted)")
    return assistant


def demo_interaction(assistant: DomainAssistant) -> None:
    print("\nDemo interaction (simulated):")
    in_domain_q = f"What are key principles in {assistant.domain_name}?"
    out_domain_q = "Explain how to bake sourdough bread."
    print(f"  Q1 (in-domain): {in_domain_q}")
    print(f"  A1: {assistant.answer(in_domain_q)}\n")
    print(f"  Q2 (out-of-domain): {out_domain_q}")
    print(f"  A2: {assistant.answer(out_domain_q)}\n")


def main(argv: list[str]) -> int:
    print("=== Llama 3 + LoRA Domain Specialization (Conceptual Demo) ===\n")
    spec = receive_domain_description(argv)
    dataset = generate_domain_specific_dataset(spec)
    artifact = simulate_lora_finetuning(spec, dataset)
    assistant = export_domain_assistant(spec, artifact)
    demo_interaction(assistant)
    print("Done. (All steps above are simulated — no real training performed.)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
