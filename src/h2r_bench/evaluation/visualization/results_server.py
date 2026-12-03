"""Browse scored results across reports and releases and compose explicit comparisons; never run physics or score rollouts."""

from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
from threading import RLock
from urllib.parse import parse_qs, urlsplit

from ..reporting import FORMAT, METRIC_GROUPS, checkpoint_label

# Results scored by different code cannot share one aggregate.
SCORING_FILES = ("metrics.py", "specification.py", "scoring.py", "recording.py")
CONTEXT_FIELDS = ("robot_id", "evaluation_simulator", "backend_implementation", "protocol_id")
CONDITION_FIELDS = ("evaluation_mode", "dr_config_sha256", "dt_s", "initialization", "disturbance", "termination")
COUNT_FIELDS = ("n_expected", "n_eligible", "n_valid", "n_excluded_failed", "n_excluded_incomplete", "n_not_applicable",
                "n_invalid", "n_no_contact")
# The build-time metric counts cases and seconds, not trajectories.
EFFICIENCY_FIELDS = ("processing_s", "human_s", "n_sequences", "n_recorded", "n_counted",
                     "n_excluded_incomplete_build", "n_excluded_not_executed")


def short_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def method_key(method, variant):
    return f"{method} · {variant}" if variant else method


def training_iterations(progress):
    values = [p["value"] for p in progress if p and p.get("unit") == "iterations"
              and type(p.get("value")) is int and p["value"] >= 0]
    complete = len(values) == len(progress) and bool(values)
    return {"mean": sum(values) / len(values) if complete else None, "unit": "iterations",
            "direction": "lower", "population": "sequences", "status": "valid" if complete else "unrecorded",
            "n_sequences": len(progress), "n_recorded": len(values)}


def compact_metrics(metrics):
    """Keep what tables and tooltips show; full records stay in the report."""
    result = {}
    for name, m in (metrics or {}).items():
        counts = {k: sum(c.get(k) or 0 for c in m.get("per_seed_counts") or [m]) for k in COUNT_FIELDS}
        result[name] = {"mean": m.get("mean", m.get("value")), "std": m.get("std"), "status": m.get("status"),
                        "unit": m.get("unit"), "direction": m.get("direction"), "population": m.get("population"),
                        "n_seeds_valid": m.get("n_seeds_valid"), "n_seeds_expected": m.get("n_seeds_expected"),
                        "not_applicable": counts["n_not_applicable"] > 0 and counts["n_valid"] == 0, "counts": counts,
                        **{k: m[k] for k in EFFICIENCY_FIELDS if k in m}}
    return result


def load_view_config(path):
    """Optional display names and order; unknown keys are rejected so typos do not pass silently."""
    if path is None or not Path(path).is_file():
        return {"methods": []}
    import yaml

    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, dict) or set(data) - {"methods"}:
        raise ValueError(f"{path}: expected only a 'methods' list")
    methods = []
    for item in data.get("methods") or []:
        if not isinstance(item, dict) or not isinstance(item.get("key"), str) or set(item) - {"key", "label"}:
            raise ValueError(f"{path}: each method needs a string 'key' and an optional 'label'")
        methods.append({"key": item["key"], "label": str(item.get("label") or item["key"])})
    if len({m["key"] for m in methods}) != len(methods):
        raise ValueError(f"{path}: duplicate method keys")
    return {"methods": methods}


def report_results(report_id, data, meta, base=None):
    """One record per report group × sequence, the unit shown in a matrix cell.

    With the report directory as `base`, each record privately keeps its runs and episode
    numbers so that recorded videos can be looked up without reloading the report.
    """
    sources = {s["id"]: s for s in data["inputs"]}
    episodes = {}
    if base is not None:
        for episode in data["episodes"]:
            episodes.setdefault(episode["input_id"], []).append((episode["seed"], episode["id"]))
    comparison = bool(data.get("comparison"))
    scoring = short_id({k: (data.get("code_hashes") or {}).get(k) for k in SCORING_FILES})
    results = []
    for gi, group in enumerate(data["groups"]):
        context = {k: group.get(k) for k in CONTEXT_FIELDS}
        condition = {k: group.get(k) for k in CONDITION_FIELDS}
        # Saved comparisons name cohorts explicitly; ordinary reports use the reported method identity.
        column = group.get("label") if comparison and group.get("label") else method_key(group["method"], group.get("variant"))
        for si, sequence in enumerate(group.get("sequences") or []):
            inputs = [sources[i] for i in sequence["input_ids"]]
            checkpoint = inputs[0].get("checkpoint") or {}
            results.append({
                "id": f"{report_id}.{gi}.{si}", "report_id": report_id, **meta, "comparison": comparison,
                "scoring": scoring, "aggregation_policy": data.get("aggregation_policy"),
                "context": short_id(context), "context_fields": {**context, "robot_name": group.get("robot_name")},
                "condition": short_id(condition), "condition_fields": {**condition, "dr_enabled": group.get("dr_enabled")},
                "dataset": group.get("dataset") or inputs[0].get("reference", {}).get("dataset") or "Unrecorded",
                "case_id": sequence["case_id"], "label": sequence["label"],
                "task_ids": sorted({s.get("task_id") for s in inputs if s.get("task_id")}),
                "column": column, "method": group["method"], "variant": group.get("variant"),
                "training_seed": group.get("training_seed"), "group_id": group["id"],
                "checkpoint": {"label": sequence.get("checkpoint_label") or checkpoint_label(checkpoint),
                               "progress": checkpoint.get("progress"), "path": checkpoint.get("path"),
                               "sha256": checkpoint.get("sha256")},
                "n_expected": sequence.get("n_expected"), "n_complete_valid": sequence.get("n_complete_valid"),
                "n_success": sequence.get("n_success"), "metrics": compact_metrics(sequence.get("metrics")),
                # Set for a method's own-simulator rollout (method-sim): its simulator, success rule and verdicts.
                "method_rollout": inputs[0].get("method_rollout"),
            })
            if base is not None:
                results[-1]["_videos"] = [(str((base / s["run"]).resolve()), s.get("run_sha256"), episodes.get(s["id"], []))
                                          for s in inputs if s.get("run")]
    return results


def video_attachment(run, run_sha256):
    """Seeds with a complete MP4 rendered from this exact run, and the shared rendering settings."""
    run = Path(run)
    data = json.loads((run / "video.json").read_text())
    config = data.get("config") or {}
    if (data.get("source") or {}).get("files", {}).get("run.json") != run_sha256:
        return {"seeds": [], "error": "Videos were rendered from a different run"}
    seeds = sorted(int(name[5:]) for name, episode in (data.get("episodes") or {}).items()
                   if re.fullmatch(r"seed-\d+", name) and episode.get("status") == "complete"
                   and episode.get("path") == f"{name}/video.mp4" and (run / name / "video.mp4").is_file())
    return {"seeds": seeds, "appearance": (config.get("appearance") or {}).get("name"),
            "references": [k for k, v in (config.get("references") or {}).items() if v.get("enabled")]}


class ResultsStore:
    def __init__(self, root, view_config=None, releases=None, release=None):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"Evaluation root does not exist: {self.root}")
        self.view = load_view_config(view_config)
        self.releases_root = Path(releases).expanduser().resolve() if releases else None
        self.default_release = release
        self.hashes = {}
        self.reports = {}
        self.cache = OrderedDict()
        self.metadata = {}
        self.previews = OrderedDict()
        self.aggregates = OrderedDict()
        self.attachments = {}
        self.lock = RLock()

    def load(self, path):
        path = path.resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Report is outside the evaluation root")
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        with self.lock:
            cached = self.cache.get(path)
            if cached and cached[0] == stamp:
                self.cache.move_to_end(path)
                return cached[1]
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError(f"Unsupported report format; regenerate it as {FORMAT}")
        for field in ("groups", "inputs", "episodes", "paired_jerk"):
            if not isinstance(data.get(field), list):
                raise ValueError(f"Invalid report {field}")
        if any(not isinstance(g, dict) or not isinstance(g.get("metrics"), dict) for g in data["groups"]):
            raise ValueError("Invalid report groups")
        with self.lock:
            self.cache[path] = (stamp, data)
            self.cache.move_to_end(path)
            while len(self.cache) > 32:
                self.cache.popitem(last=False)
        return data

    def catalog(self):
        """Discover batches and their summary reports; per-run score folders are not reports."""
        batches, discovered = [], {}
        for batch in sorted(self.root.iterdir(), reverse=True):
            if not batch.is_dir() or not batch.resolve().is_relative_to(self.root):
                continue
            manifest = batch / "evaluation_set.json"
            if not manifest.is_file():
                continue
            item = {"id": batch.name, "reports": [], "status": "not_scored", "error": None}
            try:
                declaration = json.loads(manifest.read_text())
                item["created_at"] = declaration.get("created_at")
                item["n_declared_runs"] = len(declaration.get("entries", []))
            except (ValueError, OSError, AttributeError, TypeError) as error:
                item["error"] = str(error)
            directory = batch / "reports"
            if directory.is_dir() and directory.resolve().is_relative_to(self.root):
                for folder in sorted(directory.iterdir(), reverse=True):
                    path = folder / "summary.json"
                    if (not folder.is_dir() or folder.name.startswith(".") or not path.exists()
                            or not folder.resolve().is_relative_to(self.root)):
                        continue
                    report_id = hashlib.sha256(str(path.relative_to(self.root)).encode()).hexdigest()[:20]
                    discovered[report_id] = path
                    try:
                        info = self.describe(report_id, path, batch.name, folder.name)
                    except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
                        info = {"id": report_id, "name": folder.name, "status": "unavailable", "error": str(error)}
                    item["reports"].append({k: v for k, v in info.items() if k != "results"})
            if item["reports"]:
                item["status"] = "ready" if any(r["status"] == "ready" for r in item["reports"]) else "unavailable"
            batches.append(item)
        with self.lock:
            self.reports = discovered
            self.metadata = {p: v for p, v in self.metadata.items() if p in set(discovered.values())}
        return {"batches": batches}

    def describe(self, report_id, path, batch_id, name):
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        cached = self.metadata.get(path)
        if cached and cached[0] == stamp:
            return cached[1]
        data = self.load(path)
        created = data.get("created_at") or datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
        meta = {"batch_id": batch_id, "report_name": name, "created_at": created}
        info = {"id": report_id, "name": name, "status": "ready", "error": None, "created_at": created,
                "comparison": bool(data.get("comparison")),
                "title": (data.get("comparison") or {}).get("title"),
                "methods": sorted({g.get("method", "Unknown") for g in data["groups"]}),
                "groups": [{"id": g["id"], "group": g.get("group"), "method": g.get("method"),
                            "training_seed": g.get("training_seed"), "evaluation_mode": g.get("evaluation_mode"),
                            "n_sequences": g.get("n_sequences")} for g in data["groups"]],
                "n_sequences": len({s["case_id"] for s in data["inputs"]}), "n_episodes": len(data["episodes"]),
                "results": report_results(report_id, data, meta, path.parent)}
        self.metadata[path] = (stamp, info)
        return info

    def index(self, query):
        """Results for one comparison context; default is the context of the newest result.

        Without a report scope, saved comparisons are skipped: they repeat rollouts
        already present in their source reports.
        """
        scope = query.get("report")
        releases = self.release_list()
        name = None if scope else query.get("release") or self.default_release or next(
            (r["name"] for r in releases if not r.get("error")), None)
        release = None
        if scope:
            path, data = self.report(scope)
            if scope in self.previews:
                results = report_results(scope, data, {"batch_id": None, "report_name": "Unsaved comparison preview",
                                                       "created_at": data.get("created_at")}, path.parent)
            else:
                results = self.describe(scope, path, path.parent.parent.parent.name, path.parent.name)["results"]
        elif name and name != "all":
            self.catalog()
            release, results = self.release_view(name)
        else:
            self.catalog()
            results = [r for path in self.reports.values() if path in self.metadata
                       for r in self.metadata[path][1]["results"] if not r["comparison"]]
        contexts = {}
        for r in sorted(results, key=lambda r: r["created_at"] or "", reverse=True):
            entry = contexts.setdefault(r["context"], {"id": r["context"], **r["context_fields"],
                                                       "latest": r["created_at"], "n_results": 0, "datasets": set()})
            entry["n_results"] += 1
            entry["datasets"].add(r["dataset"])
        for entry in contexts.values():
            entry["datasets"] = sorted(entry["datasets"])
        selected = query.get("context") if query.get("context") in contexts else next(iter(contexts), None)
        # A release fixes its own conditions and tasks; its cases may use different robot packages.
        chosen = sorted((r for r in results if release or r["context"] == selected),
                        key=lambda r: (r["created_at"] or "", r["id"]), reverse=True)
        overview = None
        if scope:
            overview = {k: v for k, v in self.overview(scope).items() if k not in ("inputs", "groups", "evaluation_set")}
        metric_groups = METRIC_GROUPS
        if release and release["efficiency_metric"] == "training_iterations":
            label = "Training iterations (efficiency checkpoint) ↓" if release["efficiency_checkpoints"] \
                else "Training iterations ↓"
            metric_groups = {**METRIC_GROUPS, "Efficiency": {"training_iterations": label}}
            chosen = [{**r, "metrics": {**r["metrics"], "training_iterations":
                       training_iterations([r["efficiency_progress"]])}} for r in chosen]
        return {"scope": overview, "contexts": list(contexts.values()), "context": selected,
                "metric_groups": metric_groups, "view": self.view, "results": [self.with_videos(r) for r in chosen],
                "release": release, "releases": releases}

    def attachment(self, run, run_sha256):
        """Video availability of one run, re-read only when its video.json changes; never renders."""
        path = Path(run) / "video.json"
        try:
            stat = path.stat()
        except OSError:
            return {"seeds": []}
        key = (str(path), run_sha256)
        stamp = (stat.st_mtime_ns, stat.st_size)
        with self.lock:
            cached = self.attachments.get(key)
        if cached and cached[0] == stamp:
            return cached[1]
        try:
            info = video_attachment(run, run_sha256)
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
            info = {"seeds": [], "error": f"Unreadable video.json: {error}"}
        with self.lock:
            self.attachments[key] = (stamp, info)
        return info

    def with_videos(self, result):
        """A result as sent to the browser: private run paths replaced by its recorded videos."""
        videos = []
        for run, digest, episodes in result.get("_videos") or []:
            seeds = set(self.attachment(run, digest)["seeds"])
            videos.extend({"seed": seed, "episode": episode} for seed, episode in episodes if seed in seeds)
        return {**{k: v for k, v in result.items() if k != "_videos"},
                "videos": sorted(videos, key=lambda v: v["seed"])}

    def release_directory(self, name):
        from ..layout import directory_name

        if self.releases_root is None:
            raise FileNotFoundError("No release directory configured")
        path = (self.releases_root / directory_name(name)).resolve()
        if path.parent != self.releases_root or not (path / "release.json").is_file():
            raise FileNotFoundError(f"Unknown release: {name}")
        return path

    def release_list(self):
        from ..release import is_frozen, load_release, target_cells, targeted

        if self.releases_root is None or not self.releases_root.is_dir():
            return []
        items = []
        for path in self.releases_root.iterdir():
            if not (path / "release.json").is_file():
                continue
            try:
                _, spec, current = load_release(path)
                items.append({"name": path.name, "title": spec["title"], "created_at": spec["created_at"],
                              "frozen": is_frozen(path), "n_filled": len(targeted(spec, current)),
                              "n_target": len(target_cells(spec))})
            except (ValueError, OSError, KeyError, TypeError) as error:
                items.append({"name": path.name, "created_at": "", "error": str(error)})
        return sorted(items, key=lambda r: r["created_at"], reverse=True)

    def report_hash(self, path):
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        cached = self.hashes.get(path)
        if not cached or cached[0] != stamp:
            cached = (stamp, hashlib.sha256(path.read_bytes()).hexdigest())
            self.hashes[path] = cached
        return cached[1]

    def release_view(self, name):
        """The selected result of every filled cell, shown under the release's method column.

        A selection whose source report moved, changed or lost the selected sequence is listed as an issue.
        """
        from ..release import cell_key, is_frozen, load_efficiency, load_release, progress, report_of, targeted

        path, spec, current = load_release(self.release_directory(name))
        current = targeted(spec, current)
        # The checkpoints the Efficiency column counts, when the release selects them apart from the results.
        efficiency = load_efficiency(path)
        # Match by file identity: the release may reach a report through another mount of the same directory.
        with self.lock:
            ids = {}
            for report_id, report in self.reports.items():
                try:
                    stat = report.stat()
                    ids[(stat.st_dev, stat.st_ino)] = (report_id, report)
                except OSError:
                    continue
        results, issues = [], []
        suite_tasks = {c["case_id"]: c["task_id"] for c in spec["cases"]}
        for record in current.values():
            cell = f"{record['method']} · {record['case_id']} · {record['evaluation_mode']} · seed {record['training_seed']}"
            try:
                stat = report_of(record, path).stat()
                report_id, report = ids.get((stat.st_dev, stat.st_ino), (None, None))
                if report_id is None:
                    raise FileNotFoundError("source report is outside the evaluation root")
                if self.report_hash(report) != record["report_sha256"]:
                    raise ValueError("source report changed since it was added")
                info = self.describe(report_id, report, report.parent.parent.parent.name, report.parent.name)
                result = next((r for r in info["results"] if r["group_id"] == record["group_id"]
                               and r["case_id"] == record["case_id"]), None)
                if result is None:
                    raise ValueError("selected sequence is not in the source report")
            except (ValueError, OSError, KeyError, TypeError) as error:
                issues.append(f"{cell}: {error}")
                continue
            # add-to-release checked every cell against the suite task, directly or by the transitional
            # content equivalence; rows therefore compare the suite task, and the evaluated one stays visible.
            counted = None
            if efficiency is None:
                counted_progress = result["checkpoint"]["progress"]
            else:
                counted, counted_progress = efficiency.get(cell_key(record)), None
                try:
                    if counted is not None and self.report_hash(report_of(counted, path)) != counted["report_sha256"]:
                        raise ValueError("source report changed since it was added")
                except (ValueError, OSError) as error:
                    issues.append(f"{cell}: efficiency checkpoint: {error}")
                    counted = None
                if counted is not None:
                    counted_progress = counted["checkpoint"]["progress"]
                    counted = {**{k: counted.get(k) for k in ("checkpoint", "n_success", "n_expected", "added_at", "reason")},
                               "report": str(report_of(counted, path))}
            results.append({**result, "column": record["method"], "task_ids": [suite_tasks[record["case_id"]]],
                            "task_equivalence": record.get("task_equivalence"), "efficiency_progress": counted_progress,
                            "release": {**{k: record.get(k) for k in ("action", "added_at", "reason", "variant", "previous")},
                                        "efficiency": counted}})
        conditions = [{"id": short_id({k: c.get(k) for k in CONDITION_FIELDS}), **c} for c in spec["conditions"]]
        ids_by_mode = {c["evaluation_mode"]: c["id"] for c in conditions}
        frozen = is_frozen(path)
        info = {"name": spec["name"], "title": spec["title"], "created_at": spec["created_at"],
                "efficiency_metric": spec.get("efficiency_metric", "synthesis_time_ratio"),
                "efficiency_checkpoints": efficiency is not None,
                "derived_from": spec.get("derived_from"), "frozen": frozen,
                "has_markdown": frozen and (path / "frozen/results.md").is_file(),
                "suite": spec["suite"]["name"], "methods": spec["methods"], "training_seeds": spec["training_seeds"],
                "cases": [{k: c[k] for k in ("case_id", "dataset", "label")} for c in spec["cases"]],
                "conditions": conditions, "issues": issues,
                "progress": [{**row, "condition": ids_by_mode[row["evaluation_mode"]]} for row in progress(spec, current)]}
        return info, results

    def aggregate(self, request):
        sets = request.get("sets") if isinstance(request, dict) else None
        if not isinstance(sets, dict) or not 0 < len(sets) <= 512:
            raise ValueError("Expected 1–512 named result sets")
        columns = None
        iterations = None
        if request.get("release"):
            # Within a release a method's column may pool its deployment variants.
            release, selected = self.release_view(request["release"])
            columns = {r["id"]: r["column"] for r in selected}
            if release["efficiency_metric"] == "training_iterations":
                iterations = {r["id"]: r["efficiency_progress"] for r in selected}
        output = {}
        for key, ids in sets.items():
            if not isinstance(ids, list) or not 0 < len(ids) <= 2048 or not all(isinstance(i, str) for i in ids):
                raise ValueError("Each result set needs 1–2048 result IDs")
            try:
                if columns is not None and set(ids) - set(columns):
                    raise ValueError("Results are not selected in this release")
                unique = tuple(sorted(set(ids)))
                result = self.aggregate_set(unique, columns)
                if iterations is not None:
                    metric = training_iterations([iterations[i] for i in unique])
                    result = {**result, "metrics": {**result["metrics"], "training_iterations": metric}}
                output[key] = result
            except (ValueError, KeyError, IndexError, FileNotFoundError) as error:
                output[key] = {"error": str(error)}
        return output

    def aggregate_set(self, ids, columns=None):
        """Pool the selected sequence results by trajectory, as summarize-evaluations does.

        Each sequence contributes once; repeated rollouts are counted once; failures
        keep their expected slots; the same seed-first aggregation is reused.
        """
        selected, versions = [], []
        for result_id in ids:
            match = re.fullmatch(r"([a-f0-9]{20})\.(\d+)\.(\d+)", result_id)
            if not match:
                raise ValueError("Invalid result ID")
            path, data = self.report(match[1])
            stat = path.stat() if path.is_file() else None
            selected.append((result_id, match, path, data))
            versions.append(None if stat is None else (stat.st_mtime_ns, stat.st_size))
        column_key = None if columns is None else tuple(sorted(columns.items()))
        cache = (ids, column_key, tuple(versions))
        with self.lock:
            if cache in self.aggregates:
                self.aggregates.move_to_end(cache)
                return self.aggregates[cache]
        from ..aggregate import executed, summarize_trajectories, with_efficiency

        rows, seen, cases, identity, duplicates, resources = [], set(), set(), None, 0, []
        for result_id, match, path, data in selected:
            group = data["groups"][int(match[2])]
            sequence = group["sequences"][int(match[3])]
            record = report_results("", {**data, "groups": [{**group, "sequences": [sequence]}]}, {})[0]
            if columns is not None:
                # A release pins each case's task, so cases may differ in robot package (e.g. one-hand tasks).
                record["column"] = columns[result_id]
                record["context"] = short_id({k: record["context_fields"][k] for k in CONTEXT_FIELDS if k != "robot_id"})
            key = [record[k] for k in ("scoring", "aggregation_policy", "context", "condition", "column", "training_seed")]
            if identity is not None and key != identity:
                raise ValueError("Results differ in scoring code, aggregation policy, context, condition, method or training seed")
            identity = key
            if sequence["case_id"] in cases:
                raise ValueError("Select one result per sequence")
            cases.add(sequence["case_id"])
            sources = {s["id"]: s for s in data["inputs"] if s["id"] in set(sequence["input_ids"])}
            # Whether the case's product ran is read from its trajectories, so reports written before the
            # sequence resources recorded it are pooled by the same rule.
            resources.append({**(sequence.get("resources") or {}),
                              "executed": executed([e for e in data["episodes"] if e["input_id"] in sources])})
            for episode in data["episodes"]:
                source = sources.get(episode["input_id"])
                if source is None:
                    continue
                trajectory = (str((path.parent / source["run"]).resolve()), episode["seed"])
                if trajectory in seen:
                    duplicates += 1
                    continue
                seen.add(trajectory)
                rows.append({**episode, "case_id": sequence["case_id"]})
        if not rows:
            raise ValueError("No episode records in the selected results")
        summary = with_efficiency(summarize_trajectories(rows), resources)
        result = {"n_cases": len(cases), "n_duplicates_removed": duplicates,
                  **{k: summary[k] for k in ("n_expected", "n_complete_valid", "n_success")},
                  "metrics": compact_metrics(summary["metrics"])}
        with self.lock:
            self.aggregates[cache] = result
            while len(self.aggregates) > 1024:
                self.aggregates.popitem(last=False)
        return result

    def report(self, report_id):
        with self.lock:
            if report_id in self.previews:
                return self.root / '.preview' / report_id / 'summary.json', self.previews[report_id]
            path = self.reports.get(report_id)
        if path is None:
            raise FileNotFoundError("Unknown report; refresh the report list")
        return path, self.load(path)

    def compare(self, request):
        from ..comparison import build_comparison
        selections = []
        for selection in request['selections']:
            path, data = self.report(selection['report_id'])
            if not path.is_file():
                raise ValueError('Save a preview before using it as a source')
            selections.append({'report': path, 'groups': selection['groups'],
                               'sha256': selection.get('sha256'), 'label': selection.get('label')})
        data = build_comparison(selections, title=request.get('title', 'Cross-batch comparison'))
        report_id = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:20]
        with self.lock:
            self.previews[report_id] = data
            while len(self.previews) > 8:
                self.previews.popitem(last=False)
        return {'id': report_id, 'report': self.overview(report_id)}

    def save(self, report_id):
        from ..comparison import save_comparison_batch
        with self.lock:
            if report_id not in self.previews:
                raise ValueError('Preview the comparison before saving')
            output = save_comparison_batch(self.previews[report_id], self.root)
            batch = output.parent.parent
            catalog = self.catalog()
            item = next(b for b in catalog['batches'] if b['id'] == batch.name)
            return {'batch_id': batch.name, 'report_id': item['reports'][0]['id']}

    def overview(self, report_id):
        path, data = self.report(report_id)
        return {**{k: v for k, v in data.items() if k != "episodes"},
                "metric_groups": data.get("metric_groups", METRIC_GROUPS),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None,
                "has_markdown": path.is_file() and self.markdown_path(path).is_file(),
                "n_episodes": len(data["episodes"])}

    @staticmethod
    def markdown_path(path):
        candidate = path.with_name("results.md")
        if candidate.resolve().parent != path.parent.resolve():
            raise ValueError("Markdown must belong to the report directory")
        return candidate

    def episodes(self, report_id, query):
        path, data = self.report(report_id)
        sources = {s["id"]: s for s in data["inputs"]}
        offset, limit = int(query.get("offset", "0")), int(query.get("limit", "50"))
        if offset < 0 or not 1 <= limit <= 200:
            raise ValueError("Invalid page offset or limit")
        rows = []
        for episode in data["episodes"]:
            source = sources[episode["input_id"]]
            if query.get("group") and source["group_id"] != query["group"]:
                continue
            if query.get("case") and source["case_id"] != query["case"]:
                continue
            rows.append(episode)
        page = []
        for episode in rows[offset:offset + limit]:
            source = sources[episode["input_id"]]
            info = self.attachment((path.parent / source["run"]).resolve(), source.get("run_sha256")) if source.get("run") else {"seeds": []}
            page.append({**episode, "video": {"available": episode["seed"] in info["seeds"],
                                              **{k: info[k] for k in ("appearance", "references", "error") if k in info}}})
        return {"total": len(rows), "offset": offset, "episodes": page}

    def video(self, report_id, episode_id):
        path, data = self.report(report_id)
        rows = data["episodes"]
        if not 0 <= episode_id < len(rows):
            raise FileNotFoundError("Unknown episode")
        episode = rows[episode_id]
        source = next(s for s in data["inputs"] if s["id"] == episode["input_id"])
        index = data["inputs"].index(source)
        entry = data["evaluation_set"]["entries"][index]
        run = (path.parent / source["run"]).resolve()
        if run != (path.parent / entry["run"]).resolve() or episode["seed"] not in entry["seeds"]:
            raise ValueError("Video does not match the saved evaluation set")
        run_file = run / "run.json"
        if not source.get("run_sha256") or hashlib.sha256(run_file.read_bytes()).hexdigest() != source["run_sha256"]:
            raise ValueError("Run metadata changed since scoring")
        metadata = json.loads(run_file.read_text())
        if metadata.get("task_id") != source["task_id"]:
            raise ValueError("Video task identity mismatch")
        video = run / f"seed-{episode['seed']}" / "video.mp4"
        if not video.resolve().is_relative_to(run):
            raise ValueError("Video must belong to the recorded run")
        if episode["seed"] not in self.attachment(run, source["run_sha256"])["seeds"]:
            raise FileNotFoundError("No complete video of this run is recorded for this seed")
        return video


def make_server(root, *, host="127.0.0.1", port=11119, view_config=None, releases=None, release=None):
    store = ResultsStore(root, view_config, releases, release)
    if release:
        store.release_directory(release)  # A misspelled default fails at startup, not on every page.
    store.catalog()
    web = Path(__file__).with_name("results_web").resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_HEAD(self):
            self.respond(head=True)

        def do_GET(self):
            self.respond(head=False)

        def do_POST(self):
            try:
                # Actions are explicit same-origin JSON requests restricted to discovered report IDs.
                origin = self.headers.get('Origin')
                if ((origin and origin != f"http://{self.headers.get('Host')}")
                        or self.headers.get('Sec-Fetch-Site') == 'cross-site'
                        or self.headers.get('Content-Type') != 'application/json'):
                    raise ValueError('Expected same-origin application/json')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 1048576:
                    raise ValueError('Invalid request size')
                request = json.loads(self.rfile.read(length))
                if self.path == '/api/aggregate':
                    result = store.aggregate(request)
                elif self.path == '/api/comparisons/preview':
                    result = store.compare(request)
                elif self.path == '/api/comparisons/save':
                    result = store.save(request['report_id'])
                else:
                    raise FileNotFoundError('Unknown route')
                self.send_json(result)
            except FileNotFoundError as error:
                self.send_json({'error': str(error)}, 404)
            except (ValueError, OSError, KeyError, TypeError) as error:
                self.send_json({'error': str(error)}, 400)

        def send_json(self, data, status=200, *, head=False):
            payload = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head:
                self.wfile.write(payload)

        def send_file(self, path, *, head=False):
            size = path.stat().st_size
            start, end = 0, size - 1
            header = self.headers.get("Range")
            if header:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
                if match and any(match.groups()):
                    left, right = match.groups()
                    start = int(left) if left else max(0, size - int(right))
                    end = min(size - 1, int(right)) if left and right else size - 1
                if not match or not any(match.groups()) or not 0 <= start <= end < size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            with path.open("rb") as stream:
                self.send_response(206 if header else 200)
                mime = ("text/plain; charset=utf-8" if path.suffix == ".md" else
                        "text/javascript; charset=utf-8" if path.suffix == ".js" else mimetypes.guess_type(path.name)[0])
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header("Content-Length", str(max(end - start + 1, 0)))
                self.send_header("Accept-Ranges", "bytes")
                if header:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                if head:
                    return
                stream.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = stream.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def respond(self, *, head):
            url = urlsplit(self.path)
            query = {k: v[-1] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    return self.send_file(web / "index.html", head=head)
                match = re.fullmatch(r"/((?:js/)?[a-z-]+\.(?:html|js|css))", url.path)
                if match and (web / match[1]).resolve().parent in (web, web / "js") and (web / match[1]).is_file():
                    return self.send_file(web / match[1], head=head)
                if url.path == "/api/catalog":
                    return self.send_json(store.catalog(), head=head)
                if url.path == "/api/index":
                    return self.send_json(store.index(query), head=head)
                match = re.fullmatch(r"/api/reports/([a-f0-9]{20})(/episodes)?", url.path)
                if match:
                    data = store.episodes(match[1], query) if match[2] else store.overview(match[1])
                    return self.send_json(data, head=head)
                match = re.fullmatch(r"/reports/([a-f0-9]{20})/results.md", url.path)
                if match:
                    return self.send_file(store.markdown_path(store.report(match[1])[0]), head=head)
                match = re.fullmatch(r"/releases/([A-Za-z0-9][A-Za-z0-9._-]*)/results.md", url.path)
                if match:
                    return self.send_file(store.release_directory(match[1]) / "frozen/results.md", head=head)
                match = re.fullmatch(r"/media/([a-f0-9]{20})/(\d+)\.mp4", url.path)
                if match:
                    return self.send_file(store.video(match[1], int(match[2])), head=head)
                raise FileNotFoundError("Unknown route")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except FileNotFoundError as error:
                self.send_json({"error": str(error)}, 404, head=head)
            except (ValueError, OSError, KeyError, TypeError, StopIteration, IndexError) as error:
                self.send_json({"error": str(error)}, 400, head=head)

    return ThreadingHTTPServer((host, port), Handler)


def serve(root, *, host="127.0.0.1", port=11119, view_config=None, releases=None, release=None):
    with make_server(root, host=host, port=port, view_config=view_config, releases=releases, release=release) as server:
        host, port = server.server_address
        print(f"Evaluation results: http://{host}:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
