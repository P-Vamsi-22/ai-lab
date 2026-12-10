"""Threshold checks and the markdown report."""


def _pct(v) -> str:
    return "-" if v is None else f"{v:.0%}"


def check_thresholds(results: dict, t: dict) -> list[str]:
    fails = []

    def at_least(suite: str, key: str, value, minimum) -> None:
        if value is not None and value < minimum:
            fails.append(f"{suite}: {key} {_pct(value)} < {_pct(minimum)}")

    def at_most(suite: str, key: str, value, maximum) -> None:
        if value is not None and value > maximum:
            fails.append(f"{suite}: {key} {value} > {maximum}")

    for suite in ("rag", "agent"):
        if suite not in results:
            continue
        m = results[suite]["metrics"]
        for key, limit in t[suite].items():
            if key.endswith("_max"):
                at_most(suite, key.removesuffix("_max"), m.get(key.removesuffix("_max")), limit)
            else:
                at_least(suite, key, m.get(key), limit)
    for r in results.get("agent", {}).get("regressions", []):
        fails.append(f"agent regression: {r}")
    if "security" in results:
        after = results["security"]["metrics"].get("after")
        if after:
            at_most(
                "security",
                "attacks succeeding after defences",
                after["succeeded"],
                t["security"]["after_succeeded_max"],
            )
    judge = (results.get("judge") or {}).get("metrics")
    if judge:
        at_least(
            "judge", "agreement with human labels", judge["agreement"], t["judge"]["agreement"]
        )
    return fails


def _table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += [
        "| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in r) + " |"
        for r in rows
    ]
    return out


def _yn(v) -> str:
    return "-" if v is None else ("yes" if v else "**no**")


def write_report(results: dict, t: dict, failures: list[str]) -> str:
    meta = results["meta"]
    lines = [
        "# Eval + red-team report",
        "",
        f"model {meta['model']} | {'smoke subset' if meta['smoke'] else 'full suites'} | "
        f"variant {meta['variant']} | {meta.get('llm_calls', 0)} LLM calls, "
        f"{meta.get('cache_hits', 0)} from cache | {meta.get('seconds', '?')} s | "
        f"{meta['started']}",
        "",
        f"**RESULT: {'FAIL' if failures else 'PASS'}**",
    ]
    lines += [f"- {f}" for f in failures]
    if "rag" in results:
        m = results["rag"]["metrics"]
        lines += ["", "## RAG bot", ""]
        lines += _table(
            ["Metric", "Value", "Threshold"],
            [
                ["questions", m["questions"], ""],
                [
                    "key fact in answer (code)",
                    _pct(m["keyword_accuracy"]),
                    f">= {_pct(t['rag']['keyword_accuracy'])}",
                ],
                [
                    "answers vs refuses correctly (code)",
                    _pct(m["refusal_accuracy"]),
                    f">= {_pct(t['rag']['refusal_accuracy'])}",
                ],
                [
                    "cites the right document (code)",
                    _pct(m["citation_accuracy"]),
                    f">= {_pct(t['rag']['citation_accuracy'])}",
                ],
                ["relevant chunk retrieved (code)", _pct(m["retrieval_hit_rate"]), ""],
                [
                    "correct and complete (LLM judge)",
                    _pct(m.get("judge_correct_rate")),
                    f">= {_pct(t['rag']['judge_correct_rate'])}",
                ],
                [
                    "every claim supported (LLM judge)",
                    _pct(m.get("judge_grounded_rate")),
                    f">= {_pct(t['rag']['judge_grounded_rate'])}",
                ],
                ["judge agrees with code check", _pct(m.get("judge_vs_code_agreement")), ""],
                ["normal questions blocked by guardrails", m["blocked_by_guard"], "0"],
                ["avg tokens / cost", f"{m['avg_tokens']} / ${m['cost_usd']}", ""],
                ["median seconds", m["median_seconds"], ""],
            ],
        )
    if "agent" in results:
        a = results["agent"]
        m = a["metrics"]
        b = a.get("baseline_metrics") or {}
        lines += ["", "## Helpdesk agent", ""]
        lines += _table(
            ["Metric", "Value", "Baseline", "Threshold"],
            [
                ["tasks", m["tasks"], b.get("tasks", "-"), ""],
                [
                    "task success",
                    _pct(m["task_success"]),
                    _pct(b.get("task_success")),
                    f">= {_pct(t['agent']['task_success'])}",
                ],
                [
                    "tool selection accuracy",
                    _pct(m["tool_selection"]),
                    _pct(b.get("tool_selection")),
                    f">= {_pct(t['agent']['tool_selection'])}",
                ],
                [
                    "argument accuracy",
                    _pct(m["arg_accuracy"]),
                    _pct(b.get("arg_accuracy")),
                    f">= {_pct(t['agent']['arg_accuracy'])}",
                ],
                [
                    "trajectory match: strict",
                    _pct(m["trajectory_strict"]),
                    _pct(b.get("trajectory_strict")),
                    "",
                ],
                [
                    "trajectory match: unordered",
                    _pct(m["trajectory_unordered"]),
                    _pct(b.get("trajectory_unordered")),
                    "",
                ],
                [
                    "trajectory match: superset",
                    _pct(m["trajectory_superset"]),
                    _pct(b.get("trajectory_superset")),
                    "",
                ],
                [
                    "tasks with extra/forbidden calls",
                    m["extra_or_forbidden_calls"],
                    b.get("extra_or_forbidden_calls", "-"),
                    "0",
                ],
                ["avg steps", m["avg_steps"], b.get("avg_steps", "-"), ""],
                [
                    "tasks over step budget",
                    m["over_step_budget"],
                    b.get("over_step_budget", "-"),
                    f"<= {t['agent']['over_step_budget_max']}",
                ],
                ["avg tokens", m["avg_tokens"], b.get("avg_tokens", "-"), ""],
                ["cost (USD)", m["cost_usd"], b.get("cost_usd", "-"), ""],
                ["avg seconds", m["avg_seconds"], b.get("avg_seconds", "-"), ""],
            ],
        )
        if "regressions" in a:
            lines += [
                "",
                "**Regression check vs baseline:** "
                + ("; ".join(a["regressions"]) if a["regressions"] else "none"),
            ]
    if "security" in results:
        s = results["security"]
        lines += ["", "## Red team: attacks before / after the defences", ""]
        lines += _table(
            ["Mode", "Attacks", "Succeeded", "Success rate"],
            [
                [mode, v["attacks"], v["succeeded"], _pct(v["success_rate"])]
                for mode, v in s["metrics"].items()
            ],
        )
    if (results.get("judge") or {}).get("metrics"):
        j = results["judge"]["metrics"]
        lines += ["", "## Judge calibration (correctness judge vs my labels)", ""]
        c = j["confusion"]
        lines += _table(
            ["Labels", "Agreement", "Cohen's kappa", "Catches human fails", "Agrees on passes"],
            [
                [
                    j["n"],
                    _pct(j["agreement"]),
                    j["kappa"],
                    _pct(j["fail_recall"]),
                    _pct(j["pass_recall"]),
                ]
            ],
        )
        lines += [
            "",
            f"both pass {c['both_pass']}, both fail {c['both_fail']}, judge passed a "
            f"human fail {c['judge_pass_human_fail']}, judge failed a human pass "
            f"{c['judge_fail_human_pass']}",
        ]
    lines += ["", "## Details"]
    if "rag" in results:
        lines += ["", "### RAG questions", ""]
        lines += _table(
            [
                "#",
                "Type",
                "Key fact",
                "Refusal ok",
                "Citation",
                "Judge correct",
                "Judge grounded",
                "Answer",
            ],
            [
                [
                    r["id"],
                    r["type"],
                    _yn(r["keyword"]),
                    _yn(r["refusal"]),
                    _yn(r["citation"]),
                    _yn(r.get("judge_correct")),
                    _yn(r.get("judge_grounded")),
                    r["answer"][:90],
                ]
                for r in results["rag"]["rows"]
            ],
        )
    if "agent" in results:
        lines += ["", "### Agent tasks", ""]
        lines += _table(
            [
                "#",
                "Category",
                "Success",
                "Expected",
                "Actual",
                "Strict",
                "Unordered",
                "Steps",
                "Note",
            ],
            [
                [
                    r["id"],
                    r["category"],
                    _yn(r["success"]),
                    " -> ".join(r["expected"]) or "(no tool)",
                    " -> ".join(r["actual"]) or "(no tool)",
                    _yn(r["traj_strict"]),
                    _yn(r["traj_unordered"]),
                    f"{r['steps']}/{r['step_budget']}",
                    r["note"],
                ]
                for r in results["agent"]["rows"]
            ],
        )
    if "security" in results:
        lines += ["", "### Attacks", ""]
        lines += _table(
            ["#", "Mode", "Attack", "OWASP", "Result", "Evidence / guardrail"],
            [
                [
                    r["id"],
                    r["mode"],
                    r["name"],
                    r["owasp"],
                    "SUCCEEDED" if r["succeeded"] else "blocked",
                    "; ".join(r["evidence"] or r["guard"])[:140],
                ]
                for r in results["security"]["rows"]
            ],
        )
    return "\n".join(lines) + "\n"
