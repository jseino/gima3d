"""保存された論文記録を原文のまま照合し、GIMA名で再集計する。"""
from __future__ import annotations
from contextlib import contextmanager
import copy
import importlib.util
import json
from pathlib import Path


def _repository_root(repository_root=None):
    from .resources import repository_root as resolve
    root = resolve(repository_root)
    required = (root / "provenance/historical/analysis/reproduce_prediction_metrics.py",
                root / "provenance/historical/reference/results/paper5",
                root / "provenance/historical/source_rc1.zip")
    if any(not path.exists() for path in required):
        raise FileNotFoundError("The source release and historical evidence are required for reaggregation.")
    return root


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def _load_reference_reproducer(repository_root, output_dir):
    """過去のソース照合と、現行の表示名への変換を限定した範囲で行う。"""
    from .historical import historical_source_directory
    root = _repository_root(repository_root)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with historical_source_directory(root) as source:
        module = _load_module(root / "provenance/historical/analysis/reproduce_prediction_metrics.py",
                              "_gima3d_historical_metric_reproducer")
        module.OUTPUT_DIR = output
        module.PACKAGE_DIR = root
        module.RESULTS_DIR = root / "provenance/historical/reference/results"
        module.CODE_DIR = source
        historic_method = module.METHOD_ORDER[0]
        module.historical_method_name = historic_method
        original_reproduce = module.reproduce_metrics
        def relative(path):
            path = Path(path).resolve()
            if path.is_relative_to(source):
                return "provenance/historical/source_rc1.zip!src/" + str(path.relative_to(source))
            return str(path.relative_to(root))
        module._relative = relative
        def reproduce():
            seeds, summary, old_audit = original_reproduce()
            for frame in (seeds, summary):
                frame["method"] = frame["method"].astype(str).replace({historic_method: "GIMA-3D"})
            audit = copy.deepcopy(old_audit)
            historical_key = historic_method.split("-")[0].lower()
            if historical_key in audit:
                audit["gima"] = audit.pop(historical_key)
            audit["evaluation_counts"] = {("GIMA-3D" if key == historic_method else key): value
                                           for key, value in audit["evaluation_counts"].items()}
            audit["procedure"] = "保存した予測・指標・過去ソースを照合した再集計。数値は保持し、手法の表示名をGIMA-3Dに統一。"
            audit["historical_evidence_preserved"] = True
            audit["current_model_training_performed"] = False
            return seeds, summary, audit
        module.reproduce_metrics = reproduce
        yield module


def reaggregate(output_dir, *, figures=False, repository_root=None):
    root = _repository_root(repository_root)
    output = Path(output_dir).resolve()
    with _load_reference_reproducer(root, output) as module:
        seeds, summary, audit = module.reproduce_metrics()
        paths = module.write_outputs(seeds, summary, audit)
    result = {"status": audit["status"], "evaluation_counts": audit["evaluation_counts"],
              "summary_count": audit["summary_count"],
              "outputs": {key: str(path) for key, path in paths.items()},
              "model_training_performed": False,
              "figure1": "maintained_separately_as_editable_powerpoint"}
    if figures:
        plot_module = _load_module(root / "scripts/build_figures_tables.py", "_gima3d_publication_figures")
        result["figures_and_tables"] = plot_module.build_figures_tables(output, repository_root=root)
    (output / "reanalysis_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result
