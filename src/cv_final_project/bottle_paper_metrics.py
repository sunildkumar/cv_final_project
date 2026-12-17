"""Paired scene summaries for the validation-only bottle paper analyses."""

import numpy as np

from .bottle_horizon_summary import _macro_f1


def estimate(point, sampled):
    finite = sampled[np.isfinite(sampled)]
    return dict(value=float(point) if np.isfinite(point) else None,
                ci95=np.quantile(finite, [.025, .975]).tolist() if len(finite) else None,
                defined_draws=len(finite))


class SceneSummary:
    def __init__(self, scenes, seed=2026):
        self.scenes = np.unique(scenes)
        indices = np.random.default_rng(seed).integers(
            len(self.scenes), size=(2000, len(self.scenes)))
        self.weights = np.stack([(indices == i).sum(1) for i in range(len(self.scenes))], axis=1)
        self.weights = np.vstack((np.ones(len(self.scenes)), self.weights))

    def means(self, values, scenes, selected):
        group = np.searchsorted(self.scenes, scenes[selected])
        counts = np.bincount(group, minlength=len(self.scenes))
        total = self.weights @ counts
        sums = np.bincount(group, weights=values[selected], minlength=len(self.scenes))
        return np.divide(self.weights @ sums, total, out=np.full(len(total), np.nan),
                         where=total > 0)

    def predictions(self, target, predictions, scenes):
        group = np.searchsorted(self.scenes, scenes)
        confusion = np.zeros((len(self.scenes), 3, 3))
        np.add.at(confusion, (group, target, predictions), 1)
        draws = (self.weights @ confusion.reshape(-1, 9)).reshape(-1, 3, 3)
        precision = np.divide(np.diagonal(draws, axis1=1, axis2=2), draws.sum(1),
                              out=np.zeros((len(draws), 3)), where=draws.sum(1) > 0)
        recall = np.divide(np.diagonal(draws, axis1=1, axis2=2), draws.sum(2),
                           out=np.zeros((len(draws), 3)), where=draws.sum(2) > 0)
        return np.column_stack((_macro_f1(draws), precision, recall))


def measure(draws):
    return estimate(draws[0], draws[1:])


def support(meta, mask):
    return dict(windows=int(mask.sum()), attempts=len(np.unique(meta["episode"][mask])),
                scenes=len(np.unique(meta["scene"][mask])))


def first_alerts(ends, scores, thresholds):
    eligible = np.flatnonzero(np.diff(ends) == 10) + 1
    out = np.full(len(thresholds), -1, dtype=int)
    for idx in eligible:
        alert = (out < 0) & (min(scores[idx], scores[idx - 1]) >= thresholds)
        out[alert] = ends[idx]
    return out


def warning_replay(meta, episodes, scores, draws):
    thresholds = np.r_[np.arange(101) / 100, 2.]
    scene = np.asarray([row["scene_id"] for row in episodes])
    kind = np.asarray([row["subtype"] for row in episodes])
    terminal = np.asarray([row["terminal_frame"] for row in episodes])
    successful = kind == "stable_upright"
    censored = kind == "censored"
    failure = ~(successful | censored)
    output, ledger, primary = {}, [], {}
    for arm, values in scores.items():
        issued = []
        for row in episodes:
            selected = np.flatnonzero(meta["episode"] == row["index"])
            selected = selected[np.argsort(meta["end"][selected])]
            ends = meta["end"][selected]
            bound = row["terminal_frame"] if row["terminal_frame"] >= 0 else row["native_end"] + 1
            if np.any(ends >= bound):
                raise ValueError("post-risk endpoint in warning replay")
            issued.append(first_alerts(ends, values[selected], thresholds))
        issued = np.stack(issued, axis=1)
        lead = terminal - issued
        timely = (issued >= 0) & (lead >= 1) & (lead <= 40)
        false_alarm = (issued[:, successful] >= 0).mean(1)
        sensitivity = timely[:, failure].mean(1)
        selected_points = {}
        output[arm] = dict(curve=dict(threshold=thresholds.tolist(), false_alarm=false_alarm.tolist(),
                                      timely=sensitivity.tolist()), operating_points=selected_points)
        for budget in (0, .05, .10, .20):
            choice = max(np.flatnonzero(false_alarm <= budget),
                         key=lambda i: (sensitivity[i], -false_alarm[i], thresholds[i]))
            issued_at, timely_at, lead_at = issued[choice], timely[choice], lead[choice]
            if budget == .10:
                primary[arm] = timely_at
            warned = issued_at >= 0
            leads = lead_at[failure & warned] / 20
            measures = {
                "false_alarm": (warned, successful), "censored_alert": (warned, censored),
                "timely": (timely_at, failure), "timely_at_least_0.5s": (timely_at & (lead_at >= 10), failure),
                "timely_at_least_1s": (timely_at & (lead_at >= 20), failure),
            }
            selected_points[str(budget)] = dict(
                threshold=thresholds[choice], support=dict(successful=int(successful.sum()),
                    censored=int(censored.sum()), failures=int(failure.sum()), scenes=len(np.unique(scene))),
                too_early=int((failure & warned & (lead_at > 40)).sum()),
                late=int((failure & warned & (lead_at <= 0)).sum()), missed=int((failure & ~warned).sum()),
                conditional_lead_seconds=dict(n=len(leads),
                    quantiles=np.quantile(leads, [.25, .5, .75]).tolist() if len(leads) else None),
                **{k: measure(draws.means(value, scene, selected)) for k, (value, selected) in measures.items()})
            for j, row in enumerate(episodes):
                status = ("missed" if not warned[j] else "timely" if timely_at[j]
                          else "too_early" if lead_at[j] > 40 else "late") if failure[j] else (
                              "alert" if warned[j] else "no_alert")
                ledger.append(dict(row, arm=arm, budget=budget, alert_frame=int(issued_at[j]),
                                   status=status, lead_seconds=float(lead_at[j] / 20)
                                   if warned[j] and not censored[j] else None))
    contrasts = {}
    for budget in (0, .05, .10, .20):
        picked = {name: [x for x in ledger if x["arm"] == name and x["budget"] == budget]
                  for name in scores}
        flags = {name: np.asarray([x["status"] == "timely" for x in rows], dtype=float)
                 for name, rows in picked.items()}
        contrasts[str(budget)] = {
            f"{arm}_minus_{other}": measure(draws.means(flags[arm] - flags[other], scene, failure))
            for arm, other in (("forecast", "current"), ("forecast", "clock"), ("current", "clock"))
        }
    return dict(arms=output, timely_contrasts=contrasts), ledger, primary


def landmark_table(meta, episodes, decisions, draws):
    results = {}
    y, end, scene = (meta[key] for key in ("target", "end", "scene"))
    for label, minimum in (("first", 15), ("1s", 20), ("2s", 40), ("3s", 60)):
        keep = np.zeros(len(end), dtype=bool)
        excluded = dict(terminal=0, censored_or_no_endpoint=0, unknown=0)
        scheduled = 15 + (minimum - 15 + 9) // 10 * 10
        for row in episodes:
            matches = np.flatnonzero((meta["episode"] == row["index"]) & (end == scheduled))
            if not len(matches):
                if 0 <= row["terminal_frame"] <= scheduled:
                    excluded["terminal"] += 1
                else:
                    excluded["censored_or_no_endpoint"] += 1
            elif y[matches[0]] < 0:
                excluded["unknown"] += 1
            else:
                keep[matches[0]] = True
        metrics = {}
        for arm, predicted in decisions.items():
            metrics[arm] = np.stack([draws.predictions(y[keep], pred[keep], scene[keep])
                                     for pred in predicted])
        results[label] = dict(
            endpoint=scheduled, support=support(meta, keep), excluded=excluded,
            class_counts=np.bincount(y[keep], minlength=3).tolist(),
            metrics={arm: [measure(col) for col in values.mean(0).T] for arm, values in metrics.items()},
            seed_macro_f1={arm: values[:, 0, 0].tolist() for arm, values in metrics.items()},
            macro_f1_contrasts={f"{arm}_minus_{other}": measure(
                metrics[arm][:, :, 0].mean(0) - metrics[other][:, :, 0].mean(0))
                for arm, other in (("forecast", "current"), ("forecast", "clock"), ("current", "clock"))},
        )
    return results
