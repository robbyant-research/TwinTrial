"""Recompute paper tables from the released verdicts and human annotations."""

import argparse
import csv
import itertools
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from twintrial.eval.metrics import summarize

FRANKA_OPEN, FRANKA_CLOSED, ROBOARENA = (
    "Franka419-open",
    "Franka419-closed",
    "RoboArena119-open",
)
MODELS = [
    "Real video",
    "Ctrl-World",
    "Ego-100k",
    "Ego-20k",
    "Wan-init",
    "+ real rollouts",
]
REAL_VIDEO = MODELS[0]
EPISODE_AND_POLICY_METRICS = "r tau mmrv mae bias auroc agree fsr ffr".split()


def read_json_lines(path):
    return list(map(json.loads, path.read_text().splitlines()))


def group(records, metric):
    groups = defaultdict(list)
    for row in records:
        groups[row[metric]].append(row)
    return groups


def repeat(records):
    groups_by_key = group([row for row in records if "_L06_" in row["case_id"]], "cell")
    return 100 * mean(
        (
            left["label"] == right["label"]
            for cell_records in groups_by_key.values()
            for left, right in itertools.combinations(cell_records, 2)
        )
    )


def human(records):
    valid = [row for row in records if row["human_success"] is not None]
    groups_by_key = defaultdict(list)
    for row in valid:
        groups_by_key[row["setting"], row["model"], row["stratum"]].append(row)
    numerators = np.zeros(6)
    denominators = np.zeros(6)
    for stratum in groups_by_key.values():
        for row in stratum:
            human_success, judge_success, labels = (
                row["human_success"],
                row["success"],
                row["label"],
            )
            weight = row["population"] / len(stratum)
            numerators += weight * np.array(
                [
                    1,
                    human_success if judge_success else 1 - human_success,
                    judge_success * (1 - human_success),
                    (1 - judge_success) * human_success,
                    (1 - judge_success) * labels,
                    (1 - human_success) * labels,
                ]
            )
            denominators += weight * np.array(
                [1, 1, 1 - human_success, human_success, labels, labels]
            )
    return [len(valid), *(100 * numerators[1:] / denominators[1:])]


def safe_divide(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(
        np.asarray(numerator, float), np.asarray(denominator, float)
    )
    out = np.full(numerator.shape, np.nan)
    np.divide(numerator, denominator, out=out, where=denominator != 0)
    return out


def correlation(values_array, other):
    values_array = values_array - values_array.mean(axis=1, keepdims=True)
    other = other - other.mean(axis=1, keepdims=True)
    return safe_divide(
        (values_array * other).sum(1),
        np.sqrt((values_array * values_array).sum(1) * (other * other).sum(1)),
    )


def aggregate_metrics(labels, predicted):
    i, j = np.triu_indices(labels.shape[1], 1)
    label_order = np.sign(labels[:, i] - labels[:, j])
    predicted_order = np.sign(predicted[:, i] - predicted[:, j])
    tau = safe_divide(
        (label_order * predicted_order).sum(1),
        np.sqrt((label_order != 0).sum(1) * (predicted_order != 0).sum(1)),
    )
    rank_violations = np.abs(labels[:, :, None] - labels[:, None, :]) * (
        (predicted[:, :, None] < predicted[:, None, :])
        != (labels[:, :, None] < labels[:, None, :])
    )
    return {
        "Pearson_r": correlation(labels, predicted),
        "Kendall_tau": tau,
        "MMRV": rank_violations.max(2).mean(1),
        "MAE": np.abs(predicted - labels).mean(1),
        "Bias": (predicted - labels).mean(1),
    }


def logistic_fit(features, labels):
    """Newton solver: sum logloss + 0.5 * ||slope||², intercept unpenalized."""
    design = np.column_stack([np.ones(len(features)), features])
    beta = np.zeros(3)
    penalty = np.diag([0.0, 1.0, 1.0])

    def objective(coefficients):
        logits = design @ coefficients
        return (
            np.sum(np.logaddexp(0, logits) - labels * logits)
            + 0.5 * coefficients @ penalty @ coefficients
        )

    for _ in range(100):
        logits = design @ beta
        predicted = np.exp(-np.logaddexp(0, -logits))
        grad = design.T @ (predicted - labels) + penalty @ beta
        if np.max(np.abs(grad)) < 1e-08:
            return beta
        hess = design.T @ ((predicted * (1 - predicted))[:, None] * design) + penalty
        step = np.linalg.solve(hess, grad)
        scale = 1.0
        old = objective(beta)
        while objective(beta - scale * step) > old - 0.0001 * scale * grad @ step:
            scale *= 0.5
            if scale < 1e-12:
                if np.max(np.abs(grad)) < 1e-06:
                    return beta
                raise RuntimeError("Logistic line search failed")
        beta -= scale * step
    raise RuntimeError("Logistic did not converge in 100 iterations")


def crossfit(cohort):
    features = np.column_stack([1 - cohort["s_valid"], 1 - cohort["s_judge"]])
    eligible = np.all(np.isfinite(features), axis=1) & np.isfinite(cohort["p"])
    scores = np.full(len(features), np.nan)
    tasks = sorted(set(cohort["task"]))
    assert len(tasks) == 7
    for task in tasks:
        train = eligible & (cohort["task"] != task)
        test = eligible & (cohort["task"] == task)
        if len(np.unique(cohort["correct"][train])) < 2:
            continue
        beta = logistic_fit(features[train], cohort["correct"][train].astype(float))
        scores[test] = np.exp(-np.logaddexp(0, -(beta[0] + features[test] @ beta[1:])))
    return scores


def auroc(labels, scores):
    mask = np.isfinite(scores)
    labels = labels[mask]
    scores = scores[mask]
    positive = scores[labels]
    negative = scores[~labels]
    return (
        (positive[:, None] > negative) + 0.5 * (positive[:, None] == negative)
    ).mean()


def data(records, metric):
    return np.array([row[metric] for row in records])


def pixel_metric(row, metric):
    if "pixels" in row:
        return row["pixels"][metric]
    value = [values_array[metric] for values_array in row["pixel_views"].values()]
    return mean(value) if len(value) == 3 and None not in value else np.nan


def case_weights(setting):
    """Row zero is the original sample. Remaining rows count resampled cases."""
    count = 119 if setting == ROBOARENA else 419
    rng = random.Random(0)
    draws = (
        np.array([[rng.randrange(count) for i in range(count)] for j in range(2000)])
        if setting == ROBOARENA
        else np.random.default_rng(0).integers(count, size=(2000, count))
    )
    return np.vstack(
        [np.ones(count), [np.bincount(value, minlength=count) for value in draws]]
    )


class TableValues(dict):
    """Values indexed by the four identifying columns of paper_tables.csv."""

    def record(self, table, setting, model, column, value):
        self[table, setting.lower(), model, column] = value

    def interval(self, table, setting, model, column, samples):
        self.record(table, setting, model, column, samples[0])
        ordered = np.sort(samples[1:][np.isfinite(samples[1:])])
        if setting == ROBOARENA:
            bounds = (
                ordered[int(0.025 * len(ordered))],
                ordered[int(0.975 * len(ordered)) - 1],
            )
        else:
            bounds = np.quantile(ordered, [0.025, 0.975])
        for suffix, value in zip((" lower", " upper"), bounds):
            self.record(table, setting, model, column + suffix, value)


def load_results(root):
    """Load the released cohorts, model summaries and spot-check annotations."""
    cohorts = {}
    metrics = {}
    slugs = {
        value["paper_name"]: metric
        for metric, value in json.loads((root / "models.json").read_text()).items()
    }
    for setting in (FRANKA_OPEN, FRANKA_CLOSED, ROBOARENA):
        for model in MODELS:
            if setting == FRANKA_CLOSED and model == REAL_VIDEO:
                continue
            records = read_json_lines(
                root / setting.lower() / slugs[model] / "verdicts.jsonl"
            )
            cohorts[setting, model] = records
            values_array = summarize(records)
            metrics[setting, model] = values_array
            if setting != FRANKA_CLOSED:
                real_records = cohorts[setting, REAL_VIDEO]
                if (
                    data(records, "case_id").tolist()
                    != data(real_records, "case_id").tolist()
                ):
                    raise ValueError(f"Unaligned cases for {setting}/{model}")
                for metric in ["validity", "perspectivity"]:
                    values_array["delta_" + metric] = mean(
                        (
                            row[metric] - reference[metric]
                            for row, reference in zip(
                                records, real_records, strict=True
                            )
                        )
                    )
                if model != REAL_VIDEO:
                    for metric in ["psnr", "ssim", "lpips", "fdce_px"]:
                        observations = []
                        for row in records:
                            vals = (
                                [value[metric] for value in row["pixel_views"].values()]
                                if setting == FRANKA_OPEN
                                else [row["pixels"][metric]]
                            )
                            if (
                                len(vals) == (3 if setting == FRANKA_OPEN else 1)
                                and None not in vals
                            ):
                                observations.append(mean(vals))
                        value = mean(observations)
                        values_array[metric] = value
    metrics[FRANKA_CLOSED, REAL_VIDEO] = metrics[FRANKA_OPEN, REAL_VIDEO]
    annotations = read_json_lines(root / "human-spot-check" / "annotations.jsonl")
    for base in (MODELS[3], MODELS[4]):
        for percentage in (10, 25):
            model = f"{base} ({percentage}% DROID)"
            cohorts[FRANKA_OPEN, model] = read_json_lines(
                root / FRANKA_OPEN.lower() / slugs[model] / "verdicts.jsonl"
            )
    return cohorts, metrics, annotations


def main(tables, metrics, cohorts):
    """main — Main Franka policy and episode metrics."""
    for setting in (FRANKA_OPEN, FRANKA_CLOSED):
        for model in MODELS:
            for metric, value in metrics[setting, model].items():
                tables.record("main", setting, model, metric, value)
    tables.record(
        "main",
        FRANKA_CLOSED,
        "Real repeat",
        "agree",
        repeat(cohorts[FRANKA_CLOSED, MODELS[1]]),
    )


def roboarena(tables, metrics):
    """roboarena — RoboArena episode metrics."""
    for setting in (ROBOARENA,):
        for model in MODELS:
            for metric, value in metrics[setting, model].items():
                tables.record("roboarena", setting, model, metric, value)


def fidelity(tables, metrics):
    """fidelity — Visual fidelity across settings."""
    for setting in (FRANKA_OPEN, ROBOARENA, FRANKA_CLOSED):
        for model in MODELS:
            for metric, value in metrics[setting, model].items():
                tables.record("fidelity", setting, model, metric, value)


def supp_ff_valid(tables, cohorts):
    """supp_ff_valid — Validity among false failures."""
    for model in MODELS[1:]:
        for setting in (FRANKA_OPEN, FRANKA_CLOSED):
            records = cohorts[setting, model]
            false_failures = [
                row for row in records if row["label"] and (not row["success"])
            ]
            tables.record(
                "supp_ff_valid",
                setting,
                model,
                "FF",
                f"{len(false_failures)}/{sum((row['label'] for row in records))}",
            )
            tables.record(
                "supp_ff_valid",
                setting,
                model,
                "invalid",
                100 * mean((row["validity"] <= 2 for row in false_failures)),
            )


def supp_cells(tables, cohorts):
    """supp_cells — Real outcomes by task and policy."""
    for task_name in ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "ALL"]:
        filt = lambda records: [
            row for row in records if task_name == "ALL" or row["task"] == task_name
        ]
        records = filt(cohorts[FRANKA_OPEN, REAL_VIDEO])
        closed = filt(cohorts[FRANKA_CLOSED, MODELS[1]])
        for policy in ["pi05", "pi0fast", "pi0", "ALL"]:
            value = [
                row["label"]
                for row in records
                if policy == "ALL" or row["policy"].replace("pi0_fast", "pi0fast") == policy
            ]
            tables.record(
                "supp_cells",
                FRANKA_OPEN,
                task_name,
                policy,
                f"{sum(value)}/{len(value)}",
            )
        tables.record(
            "supp_cells",
            FRANKA_CLOSED,
            task_name,
            "success",
            sum((row["label"] for row in closed)),
        )
        tables.record("supp_cells", FRANKA_CLOSED, task_name, "repeat", repeat(closed))
        values_array = summarize(records)
        for metric in ["agree", "fsr", "ffr"]:
            tables.record(
                "supp_cells",
                FRANKA_OPEN,
                task_name,
                metric,
                values_array[metric] if values_array[metric] is not None else 0,
            )


def supp_judge_gen(tables, annotations):
    """supp_judge_gen — Stratified human spot check and pooled confidence intervals."""
    for row in annotations:
        value = [
            x == "成功" for x in row["annotations"].values() if x in ("成功", "失败")
        ]
        row["human_success"] = mean(value) if value else None
    for setting, model in [
        (FRANKA_OPEN, MODELS[3]),
        (FRANKA_OPEN, MODELS[1]),
        (FRANKA_CLOSED, MODELS[3]),
        (FRANKA_CLOSED, MODELS[1]),
        ("all", "all"),
    ]:
        records = [
            row
            for row in annotations
            if setting == "all" or (row["setting"], row["model"]) == (setting, model)
        ]
        for metric, value in zip(
            ["n", "agree", "fsr", "ffr", "judge_ffr", "human_ffr"], human(records)
        ):
            tables.record("supp_judge_gen", setting, model, metric, value)
    groups_by_key = defaultdict(list)
    for row in annotations:
        groups_by_key[row["setting"], row["model"], row["stratum"]].append(row)
    rng = random.Random(0)
    boot = np.array(
        [
            human(
                [
                    row
                    for value in groups_by_key.values()
                    for row in (
                        value
                        if len(value) == value[0]["population"]
                        else [rng.choice(value) for _ in value]
                    )
                ]
            )
            for _ in range(2000)
        ]
    )
    for i in [1, 5]:
        values_array = np.sort(boot[:, i])
        for tag, val in zip(["lower", "upper"], [values_array[50], values_array[1949]]):
            tables.record(
                "supp_judge_gen",
                "all",
                "all",
                ("agree" if i == 1 else "human_ffr") + " " + tag,
                val,
            )


def grouped_rates(weights, values, groups):
    return np.column_stack(
        [
            weights[:, groups == group_name]
            @ values[groups == group_name]
            / weights[:, groups == group_name].sum(1)
            for group_name in sorted(set(groups))
        ]
    )


def cohort_samples(setting, model, records, real_records, weights):
    count = weights.shape[1]
    labels = data(records, "label")
    predicted = data(records, "success")
    confidence = data(records, "success_score")
    correct = predicted == labels
    value = data(records, "validity")
    perspectivity = data(records, "perspectivity")
    delta = value - data(real_records, "validity")
    perspective_difference = perspectivity - data(real_records, "perspectivity")
    samples = {}
    pos = confidence[labels, None]
    neg = confidence[~labels]
    pairwise_credit = (pos > neg) + 0.5 * (pos == neg)
    samples.update(
        auroc=safe_divide(
            (weights[:, labels] @ pairwise_credit * weights[:, ~labels]).sum(1),
            weights @ labels * (weights @ ~labels),
        ),
        agree=100 * (weights @ correct) / count,
        ffr=100 * safe_divide(weights @ (labels & ~predicted), weights @ labels),
        fsr=100 * safe_divide(weights @ (~labels & predicted), weights @ ~labels),
        invalid=100 * (weights @ (value <= 2)) / count,
        delta_validity=weights @ delta / count,
        delta_perspectivity=weights @ perspective_difference / count,
        validity=weights @ value / count,
        perspectivity=weights @ perspectivity / count,
    )
    samples["ba"] = 1 - (samples["ffr"] + samples["fsr"]) / 200
    if setting != ROBOARENA:
        cell = data(records, "cell")
        cell_labels, cell_predictions = (
            grouped_rates(weights, labels, cell),
            grouped_rates(weights, predicted, cell),
        )
        stats = aggregate_metrics(cell_labels, cell_predictions)
        samples.update(zip(EPISODE_AND_POLICY_METRICS[:5], stats.values()))
    if model != REAL_VIDEO and setting != FRANKA_CLOSED:
        for metric in ["psnr", "ssim", "lpips", "fdce_px"]:
            values_array = np.array(
                [pixel_metric(row, metric) for row in records], dtype=float
            )
            samples[metric] = safe_divide(
                weights @ np.nan_to_num(values_array),
                weights @ np.isfinite(values_array),
            )
            if setting == FRANKA_OPEN:
                sessions = np.array(
                    [re.search("_S([0-9a-f]+)-", row["case_id"])[1] for row in records]
                )
                ok = np.isfinite(values_array)
                counts = np.array(
                    [
                        (ok & (sessions == session_id)).sum()
                        for session_id in sorted(set(sessions))
                    ]
                )
                sums = np.array(
                    [
                        values_array[ok & (sessions == session_id)].sum()
                        for session_id in sorted(set(sessions))
                    ]
                )
                draw = np.random.default_rng(20261109).integers(
                    len(counts), size=(10000, len(counts))
                )
                samples[metric] = np.r_[
                    np.nanmean(values_array),
                    sums[draw].sum(1) / counts[draw].sum(1),
                ]
    return samples


def bootstrap_samples(cohorts):
    """Draw each setting in publication order and reuse its samples across tables."""
    weights_by_setting = {}
    bootstrap = {}
    for setting in (FRANKA_OPEN, ROBOARENA, FRANKA_CLOSED):
        weights = case_weights(setting)
        weights_by_setting[setting] = weights
        for model in MODELS:
            records = cohorts.get((setting, model), cohorts[FRANKA_OPEN, REAL_VIDEO])
            real_records = cohorts[
                ROBOARENA if setting == ROBOARENA else FRANKA_OPEN, REAL_VIDEO
            ]
            bootstrap[setting, model] = cohort_samples(
                setting, model, records, real_records, weights
            )
    return weights_by_setting, bootstrap


def franka_cohorts(cohorts, include_real=False):
    for setting in (FRANKA_OPEN, FRANKA_CLOSED):
        for model in MODELS:
            if model == REAL_VIDEO and (not include_real or setting == FRANKA_CLOSED):
                continue
            yield setting, model, cohorts[setting, model]


def supp_agg(tables, cohorts, weights_by_setting):
    """supp_agg — Alternative policy, within-task and progress aggregations."""
    for setting, model, records in franka_cohorts(cohorts, include_real=True):
        weights = weights_by_setting[setting]
        real_records = cohorts[FRANKA_OPEN, REAL_VIDEO]
        labels = data(records, "label")
        predicted = data(records, "success")
        cell = data(records, "cell")
        policies = data(records, "policy")
        cell_labels = grouped_rates(weights, labels, cell)
        cell_predictions = grouped_rates(weights, predicted, cell)
        task_labels = cell_labels[:1].reshape(7, 3)
        task_predictions = cell_predictions[:1].reshape(7, 3)
        sub = aggregate_metrics(task_labels, task_predictions)
        real_progress = data(real_records, "progress") / 100
        progress = data(records, "progress") / 100
        values_array = [
            value[0]
            for value in aggregate_metrics(
                grouped_rates(weights, labels, policies)[:1],
                grouped_rates(weights, predicted, policies)[:1],
            ).values()
        ] + [
            correlation(
                (task_labels - task_labels.mean(1, keepdims=True)).reshape(1, -1),
                (task_predictions - task_predictions.mean(1, keepdims=True)).reshape(
                    1, -1
                ),
            )[0],
            sub["Kendall_tau"].mean(),
            sub["MMRV"].mean(),
            correlation(
                grouped_rates(weights, real_progress, cell)[:1],
                grouped_rates(weights, progress, cell)[:1],
            )[0],
            abs(
                grouped_rates(weights, real_progress, cell)[0]
                - grouped_rates(weights, progress, cell)[0]
            ).mean(),
        ]
        for metric, val in zip(
            ["policy " + metric for metric in EPISODE_AND_POLICY_METRICS[:5]]
            + [
                "detrended r",
                "within tau",
                "within MMRV",
                "progress r",
                "progress MAE",
            ],
            values_array,
        ):
            tables.record("supp_agg", setting, model, metric, val)


def supp_ci(tables, bootstrap, cohorts, weights):
    """supp_ci — Bootstrap intervals for policy and episode metrics."""
    for (setting, model), samples in bootstrap.items():
        for metric in EPISODE_AND_POLICY_METRICS:
            if metric in samples:
                tables.interval("supp_ci", setting, model, metric, samples[metric])
    records = cohorts[FRANKA_CLOSED, MODELS[-1]]
    matching_pairs = np.zeros(len(weights))
    total_pairs = matching_pairs.copy()
    for observations in group(
        [row for row in records if "_L06_" in row["case_id"]], "cell"
    ).values():
        idx = {row["case_id"]: i for i, row in enumerate(records)}
        for values_array, other in itertools.combinations(observations, 2):
            pair_weight = (
                weights[:, idx[values_array["case_id"]]]
                * weights[:, idx[other["case_id"]]]
            )
            matching_pairs += pair_weight * (values_array["label"] == other["label"])
            total_pairs += pair_weight
    tables.interval(
        "supp_ci",
        FRANKA_CLOSED,
        "Real repeat",
        "agree",
        100 * matching_pairs / total_pairs,
    )


def supp_ci_fid(tables, bootstrap):
    """supp_ci_fid — Bootstrap intervals for fidelity metrics."""
    for (setting, model), samples in bootstrap.items():
        for metric in [
            "psnr",
            "ssim",
            "lpips",
            "fdce_px",
            "perspectivity",
            "validity",
            "delta_perspectivity",
            "delta_validity",
            "invalid",
        ]:
            if metric in samples:
                tables.interval("supp_ci_fid", setting, model, metric, samples[metric])


def supp_fid_auroc(tables, cohorts):
    """supp_fid_auroc — Fidelity as a predictor of correct verdicts."""
    pool = defaultdict(list)
    for setting, model, records in franka_cohorts(cohorts):
        real_records = cohorts[FRANKA_OPEN, REAL_VIDEO]
        labels = data(records, "label")
        correct = data(records, "success") == labels
        validity = data(records, "validity")
        perspectivity = data(records, "perspectivity")
        delta = validity - data(real_records, "validity")
        scores = (
            [
                np.array([pixel_metric(row, metric) for row in records]) * sign
                for metric, sign in [
                    ("psnr", 1),
                    ("ssim", 1),
                    ("lpips", -1),
                    ("fdce_px", -1),
                ]
            ]
            + [
                np.array(
                    [
                        sum((view["Perspectivity"]["score"] for view in row["views"]))
                        - sum(
                            (
                                view["Perspectivity"]["score"]
                                for view in real_record["views"]
                            )
                        )
                        for row, real_record in zip(records, real_records)
                    ]
                ),
                delta,
            ]
            if setting == FRANKA_OPEN
            else [perspectivity, validity]
        )
        for metric, score in enumerate(scores):
            pool[setting, metric].append((correct, labels, score))
            col = (1 if setting == FRANKA_OPEN else 7) + metric
            tables.record(
                "supp_fid_auroc",
                setting,
                model,
                [
                    "PSNR",
                    "SSIM",
                    "LPIPS",
                    "FDCE",
                    "delta perspective",
                    "delta validity",
                    "perspective",
                    "validity",
                ][col - 1],
                auroc(correct[labels], score[labels]),
            )
    for setting in (FRANKA_OPEN, FRANKA_CLOSED):
        for metric in range(6 if setting == FRANKA_OPEN else 2):
            correct, labels, values_array = map(
                np.concatenate, zip(*pool[setting, metric])
            )
            col = (1 if setting == FRANKA_OPEN else 7) + metric
            for i, other in [(5, labels), (6, np.ones_like(labels))]:
                tables.record(
                    "supp_fid_auroc",
                    setting,
                    "Pooled successes" if i == 5 else "Pooled all",
                    str(col),
                    auroc(correct[other], values_array[other]),
                )


def supp_trust(tables, cohorts):
    """supp_trust — Confidence and selective agreement."""
    pool = defaultdict(list)
    for setting, model, records in franka_cohorts(cohorts):
        labels = data(records, "label")
        predicted = data(records, "success")
        correct = predicted == labels
        confidence = data(records, "success_score")
        validity = data(records, "validity")
        task = data(records, "task")
        count = len(records)
        validity_score = validity / 5
        judge_score = abs(2 * confidence - 1)
        score = crossfit(
            dict(
                s_valid=validity_score,
                s_judge=judge_score,
                p=predicted,
                task=task,
                correct=correct,
                model=model,
            )
        )
        vals = [100 * correct.mean()]
        for selection_score in [validity_score, judge_score, score]:
            for coverage in [0.7, 0.5]:
                ids = np.argsort(-selection_score, kind="stable")[
                    : math.ceil(count * coverage)
                ]
                vals.append(100 * correct[ids].mean())
                if selection_score is judge_score and coverage == 0.7:
                    kept = f"{100 * labels[ids].sum() / labels.sum():.0f}/{100 * (~labels[ids]).sum() / (~labels).sum():.0f}"
        vals.extend(
            [
                kept,
                auroc(correct[labels], validity_score[labels]),
                auroc(correct[labels], judge_score[labels]),
                auroc(correct, score),
            ]
        )
        pool[setting, "trust"].append((correct[labels], judge_score[labels]))
        for metric, val in zip(
            [
                "all",
                "valid 70",
                "valid 50",
                "confidence 70",
                "confidence 50",
                "combined 70",
                "combined 50",
                "kept S/F",
                "valid AUROC S",
                "confidence AUROC S",
                "combined AUROC",
            ],
            vals,
        ):
            tables.record("supp_trust", setting, model, metric, val)
    for setting in (FRANKA_OPEN, FRANKA_CLOSED):
        correct, reference = map(np.concatenate, zip(*pool[setting, "trust"]))
        tables.record(
            "supp_trust",
            setting,
            "Pooled",
            "confidence AUROC S",
            auroc(correct, reference),
        )


def supp_ra_paired(tables, bootstrap):
    """supp_ra_paired — Paired RoboArena model differences."""
    for first_model, second_model in [(3, 4), (2, 3), (5, 3), (2, 1), (1, 3)]:
        for metric in [
            "agree",
            "ba",
            "auroc",
            "delta_perspectivity",
            "delta_validity",
            "invalid",
        ]:
            tables.interval(
                "supp_ra_paired",
                ROBOARENA,
                MODELS[first_model] + " vs. " + MODELS[second_model],
                metric,
                bootstrap[ROBOARENA, MODELS[first_model]][metric]
                - bootstrap[ROBOARENA, MODELS[second_model]][metric],
            )


def supp_fewdata(tables, cohorts):
    """supp_fewdata — Reduced-data training and paired agreement differences."""
    weights = case_weights(FRANKA_OPEN)
    for i in range(6):
        base = MODELS[3 if i < 3 else 4]
        percentage = [10, 25, 100][i % 3]
        model = base if percentage == 100 else f"{base} ({percentage}% DROID)"
        records = cohorts[FRANKA_OPEN, model]
        baseline = cohorts[FRANKA_OPEN, base]
        by_id = {row["case_id"]: row for row in records}
        ids = [row["case_id"] for row in baseline]
        if len(by_id) != len(records) or len(set(ids)) != len(ids) or by_id.keys() != set(ids):
            raise ValueError(f"Unpaired or duplicate cases for {model}")
        records = [by_id[key] for key in ids]
        if any(a["label"] != b["label"] for a, b in zip(records, baseline)):
            raise ValueError(f"Inconsistent paired labels for {model}")
        summary = summarize(records)
        for metric in ["auroc", "agree", "ffr", "psnr", "fdce_px"]:
            value = (
                summary[metric]
                if metric in summary
                else np.nanmean([pixel_metric(row, metric) for row in records])
            )
            tables.record("supp_fewdata", FRANKA_OPEN, model, metric, value)
        if percentage != 100:
            diff = np.array(
                [
                    int(row["success"] == row["label"])
                    - int(baseline_record["success"] == baseline_record["label"])
                    for row, baseline_record in zip(records, baseline)
                ]
            )
            tables.interval(
                "supp_fewdata",
                FRANKA_OPEN,
                model,
                "delta agree",
                100 * (weights @ diff) / 419,
            )


def reproduce(root):
    cohorts, metrics, annotations = load_results(root)
    tables = TableValues()
    main(tables, metrics, cohorts)
    roboarena(tables, metrics)
    fidelity(tables, metrics)
    supp_ff_valid(tables, cohorts)
    supp_cells(tables, cohorts)
    supp_judge_gen(tables, annotations)
    weights, bootstrap = bootstrap_samples(cohorts)
    supp_agg(tables, cohorts, weights)
    supp_ci(tables, bootstrap, cohorts, weights[FRANKA_CLOSED])
    supp_ci_fid(tables, bootstrap)
    supp_fid_auroc(tables, cohorts)
    supp_trust(tables, cohorts)
    supp_ra_paired(tables, bootstrap)
    supp_fewdata(tables, cohorts)
    return tables


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("tables.csv"))
    args = parser.parse_args()
    reference = args.results_dir / "paper_tables.csv"
    if reference.resolve() == args.output.resolve():
        parser.error("Choose an output path different from the paper reference.")
    with reference.open(newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        rows = list(reader)
    values = reproduce(args.results_dir)
    counts = defaultdict(Counter)
    for row in rows:
        key = tuple(row[field] for field in ("table", "setting", "row", "column"))
        value = values[key]
        paper = row["paper"]
        if "/" in paper:
            actual = str(value)
            match = actual == paper
        else:
            actual = f"{value:.{len(paper.partition('.')[2])}f}"
            match = float(actual) == float(paper)
        row.update(recomputed=actual, match=str(match), evidence="case-level replay")
        counts[key[0]][match] += 1
        if not match:
            print(" / ".join(key), f"paper={paper} recomputed={actual}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for table, totals in counts.items():
        print(f"{table}: {totals[True]} matched, {totals[False]} mismatched")


if __name__ == "__main__":
    cli()
