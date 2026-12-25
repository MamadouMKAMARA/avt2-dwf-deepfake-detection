"""Chain the experiments of docs/experiments.md (leak checks, E1, E2, E3, E6) in one command.

Real mode submits each step with ``sbatch --wait`` (run it on the cluster login node) and reads
the AUC of ``audio_only`` from the results registry: above 0.60 on DF-TIMIT the chain stops
before the other E3 variants and E6, with exit code 3 ("fuite à chercher").

Usage:
    python scripts/run_all_experiments.py --run-gele <run> --run-finetune <run>
    python scripts/run_all_experiments.py --dry-run          # print and validate, run nothing
    python scripts/run_all_experiments.py --synthetic        # whole chain on fake data, no cluster
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))  # runs without an editable install
VARIANTS = ("avt2_dwf", "face_only", "audio_only", "concat")
SEEDS = (42, 1, 2)
AUDIO_AUC_LIMIT = 0.60
EXIT_LEAK = 3
CONDITIONS = ("tous_crf32", "bruit_gauss_s8", "bruit_gauss_s16", "redim_x0.5", "redim_x0.25")
STOP_MESSAGE = (
    "STOP : fuite à chercher (audio seul : AUC test {auc:.3f} > {limit:.2f} sur DF-TIMIT). "
    "Lancer scripts/check_leaks.py puis comparer les formats (codec, débit) y compris l'audio."
)


def run_id(variant: str, seed: int, tag: str = "abl") -> str:
    return f"{tag}_dftimit_{variant}_s{seed}"


@dataclass
class Step:
    """One step: a title, the command it stands for, and what to do in synthetic mode."""

    stage: str
    title: str
    argv: list[str] = field(default_factory=list)
    sim: Callable[[], None] | None = None
    gate: bool = False  # True: read audio_only AUC, stop the chain above the limit


def build_plan(args: argparse.Namespace, sim: Synthetic | None = None) -> list[Step]:
    """Every step of the protocol, in order, with its command line."""
    py, proc = sys.executable, args.processed

    def sbatch(script: str, array: str | None, **env: str) -> list[str]:
        exports = ",".join(["ALL", *(f"{k}={v}" for k, v in env.items())])
        cmd = ["sbatch", "--wait"] + ([f"--array={array}"] if array else [])
        return [*cmd, f"--export={exports}", f"slurm/{script}"]

    def s(fn_name: str) -> Callable[[], None] | None:
        return getattr(sim, fn_name) if sim else None

    gele, fine = args.run_gele, args.run_finetune
    e3_runs = ",".join(run_id(v, 42) for v in VARIANTS)
    plan = [
        Step(
            "leaks",
            "contrôles de fuite",
            [py, "scripts/check_leaks.py", "data=dftimit", f"data.processed_root={proc}"],
            s("leaks"),
        ),
        Step("E1", "E1 gelé", sbatch("evaluate.sbatch", None, MODEL="avt2_dwf", RUN=gele), s("e1")),
        Step("E1", "E1 fine-tuné", sbatch("evaluate.sbatch", None, MODEL="avt2_dwf", RUN=fine)),
        *(
            [
                Step(
                    "E1",
                    "E1 DFDC",
                    sbatch(
                        "evaluate.sbatch",
                        None,
                        MODEL="avt2_dwf",
                        RUN=fine,
                        DATA="dfdc",
                        GROUP="false",
                        CROSS="true",
                    ),
                ),
            ]
            if args.with_dfdc
            else []
        ),
        Step("E2", "E2 trois graines", sbatch("ablation.sbatch", "0-2", PROCESSED=proc), s("e2")),
        Step(
            "E3", "E3 audio seul", sbatch("ablation.sbatch", "6-8", PROCESSED=proc), s("e3_audio")
        ),
        Step("E3", "règle d'arrêt audio seul", gate=True),
        Step(
            "E3",
            "E3 autres variantes",
            sbatch("ablation.sbatch", "3-5,9-11%4", PROCESSED=proc),
            s("e3_rest"),
        ),
        Step("E6", "E6 prétraitement", sbatch("robustness.sbatch", "0-4", STAGE="preprocess")),
        Step(
            "E6",
            "E6 évaluation",
            sbatch(
                "robustness.sbatch",
                "0",
                STAGE="evaluate",
                MODEL="avt2_dwf",
                RUN=run_id("avt2_dwf", 42),
                SEED="42",
                REFERENCE="vrais_h264",
            ),
            s("e6"),
        ),
        Step(
            "tables",
            "tableau E1",
            [py, "scripts/compare_runs.py", f"+runs=[{gele},{fine}]", f"+output={args.output}/e1"],
        ),
        Step(
            "tables",
            "tableau E2-E3",
            [py, "scripts/compare_runs.py", f"+runs=[{e3_runs}]", f"+output={args.output}"],
            s("table"),
        ),
    ]
    return plan


class Synthetic:
    """Fake data in a work folder: a registry, per-clip predictions, a small manifest."""

    def __init__(self, workdir: Path, audio_auc: float) -> None:
        self.dir, self.audio_auc = workdir, audio_auc
        self.registry = workdir / "registry.csv"
        self.output = workdir / "compare"

    def _write(self, run: str, auc: float, seed: int) -> None:
        import numpy as np
        from scipy.stats import norm

        from avt2_dwf.evaluation.registry import append_to_registry, registry_row

        rng = np.random.default_rng(seed)
        shift = np.sqrt(2) * norm.ppf(min(max(auc, 0.001), 0.999))
        pred = self.dir / "predictions" / run / "test_best.csv"
        pred.parent.mkdir(parents=True, exist_ok=True)
        with pred.open("w") as fh:
            fh.write("id,label,speaker,margin_fake\n")
            for i in range(140):
                label = i % 2
                fh.write(f"c{i},{label},s{i % 7},{label * shift + rng.normal():.5f}\n")
        row = registry_row(
            run_id=run,
            split="test",
            seed=seed,
            git_sha="synthetic",
            ckpt_git_sha=None,
            checkpoint="synthetic",
            metrics={"auc": auc, "n_test_speakers": 7, "predictions": str(pred)},
        )
        append_to_registry(self.registry, row)

    def leaks(self) -> None:
        from avt2_dwf.data.leak_checks import check_manifest
        from avt2_dwf.data.preprocessing.clip_source import derive_speaker

        records = [
            {"id": f"{lab}__{ds}__fab{s}0__s{i}", "label": lab, "path": f"{lab}/{s}/{i}"}
            for s in range(12)
            for i in range(3)
            for lab, ds in (("real", "vidtimit"), ("fake", "deepfaketimit"))
        ]
        report = check_manifest(
            records,
            ratios=(0.7, 0.1, 0.2),
            seed=42,
            group_fn=lambda r: derive_speaker(str(r["id"])),
        )
        if report.leaks:
            raise RuntimeError("synthetic manifest leaks")
        print("synthetic manifest: no leak")

    def e1(self) -> None:
        self._write("synth_gele", 0.858, 1)
        self._write("synth_finetune", 0.998, 2)

    def e2(self) -> None:
        for seed in SEEDS:
            self._write(run_id("avt2_dwf", seed), 0.93, seed)

    def e3_audio(self) -> None:
        for seed in SEEDS:
            self._write(run_id("audio_only", seed), self.audio_auc, seed + 10)

    def e3_rest(self) -> None:
        for variant, auc in (("face_only", 0.90), ("concat", 0.92)):
            for seed in SEEDS:
                self._write(run_id(variant, seed), auc, seed + 20)

    def e6(self) -> None:
        for i, cond in enumerate(CONDITIONS):
            self._write(f"robust_{cond}", 0.9 - 0.05 * i, 30 + i)

    def table(self) -> None:
        from avt2_dwf.evaluation.compare import run_comparison

        runs = [run_id(v, 42) for v in VARIANTS]
        run_comparison(self.registry, runs, "test", self.output)
        print((self.output / "comparison.md").read_text())


def audio_only_auc(registry: Path) -> float | None:
    """Highest test AUC of the audio_only runs in the registry (None if none)."""
    from avt2_dwf.evaluation.compare import read_registry

    wanted = {run_id("audio_only", s) for s in SEEDS}
    last: dict[str, dict] = {}
    for r in read_registry(registry):  # a rerun replaces the earlier row of its run
        if r.get("run_id") in wanted and r.get("split") == "test":
            last[r["run_id"]] = r
    aucs = [float(r["auc"]) for r in last.values() if r.get("auc")]
    return max(aucs) if aucs else None


def validate(step: Step, repo: Path) -> None:
    """Dry-run check: each script a command names must exist."""
    for token in step.argv:
        target = token.split("=")[-1] if token.startswith("--export") else token
        if target.endswith((".py", ".sbatch")) and not (repo / target).is_file():
            sys.exit(f"Missing file for step {step.title!r}: {target}")


def main(argv: list[str] | None = None, runner: Callable = subprocess.run) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="print and validate, run nothing")
    p.add_argument("--synthetic", action="store_true", help="whole chain on fake local data")
    p.add_argument("--workdir", type=Path, help="synthetic work folder (default: a temp folder)")
    p.add_argument("--audio-auc", type=float, default=0.5, help="synthetic audio_only AUC")
    p.add_argument("--run-gele", default="<run_gele>")
    p.add_argument("--run-finetune", default="<run_finetune>")
    p.add_argument("--processed", default="data/processed/dftimit_vrais_h264")
    p.add_argument("--registry", help="default: $RESULTS_ROOT or <repo>/results, then registry.csv")
    p.add_argument("--with-dfdc", action="store_true", help="also evaluate on DFDC (E1)")
    p.add_argument("--output", default="outputs/compare_all")
    p.add_argument("--repo", type=Path, default=REPO)
    args = p.parse_args(argv)
    if not (args.dry_run or args.synthetic) and "<" in args.run_gele + args.run_finetune:
        p.error("--run-gele et --run-finetune requis")

    sim = None
    if args.synthetic:
        work = args.workdir or Path(tempfile.mkdtemp(prefix="avt2_chain_"))
        work.mkdir(parents=True, exist_ok=True)
        sim = Synthetic(work, args.audio_auc)
        args.run_gele, args.run_finetune = "synth_gele", "synth_finetune"
        print(f"synthetic mode, work folder: {work}")
    plan = build_plan(args, sim)

    stage = None
    for step in plan:
        if step.stage != stage:
            stage = step.stage
            print(f"\n== {stage} ==")
        if step.gate:
            if sim:
                registry = sim.registry
            elif args.registry:
                registry = args.repo / args.registry  # absolute paths stay as given
            else:
                root = os.environ.get("RESULTS_ROOT", args.repo / "results")
                registry = Path(root) / "registry.csv"
            if args.dry_run:
                print(f"[gate] stop if audio_only AUC > {AUDIO_AUC_LIMIT} in {registry}")
                continue
            auc = audio_only_auc(registry)
            if auc is None:
                print("STOP : no audio_only result in the registry.", file=sys.stderr)
                return 2
            print(f"audio_only AUC (max over seeds): {auc:.3f}")
            if auc > AUDIO_AUC_LIMIT:
                print(STOP_MESSAGE.format(auc=auc, limit=AUDIO_AUC_LIMIT), file=sys.stderr)
                return EXIT_LEAK
            continue
        if step.argv:
            print(f"[{step.title}] {shlex.join(step.argv)}")
        if args.dry_run:
            validate(step, args.repo)
        elif sim:
            if step.sim:
                step.sim()
        else:
            runner(step.argv, cwd=args.repo, check=True)
    print("\nchaîne terminée" + (" (dry-run : rien lancé)" if args.dry_run else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
