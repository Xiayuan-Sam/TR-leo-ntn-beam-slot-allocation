"""Validate the experiment set and render the numerical LaTeX fragments."""
import csv
from pathlib import Path
from statistics import mean, stdev
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"


def read(name, n):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n:
        raise ValueError(f"{name}: expected {n} rows, got {len(rows)}")
    return rows


def group(rows, method, n):
    data = [r for r in rows if r["method"] == method]
    if len(data) != n or len({(r.get("value"), r["epoch"]) for r in data}) != n:
        raise ValueError(f"Incomplete or duplicated {method} runs")
    return data


def series(rows, column):
    return np.array([float(r[column]) for r in rows])


def pct(x, digits=2):
    return f"{x:.{digits}f}" + r"\%"


def gain(x, y):
    return 100 * (x / y - 1)


def table(rows):
    # Close the last row in experiments.tex, after LaTeX has finished \input.
    # This keeps \bottomrule immediately after the row break in the alignment.
    return (r" \\" + "\n").join(" & ".join(map(str, row)) for row in rows) + "\n"


def generate():
    files, metrics = {}, {}
    raw = (read("full_pass_313_quota", 125) + read("full_pass_313_strong_baselines", 250)
           + read("full_pass_313_budget", 250))
    policies = ["cold_service", "interleaved_service", "multistart_service", "budget_service", "local_service"]
    runs = [sorted(group(raw, k, 125), key=lambda r: int(r["epoch"])) for k in policies]
    rows, rates = [], []
    for name, a in zip(["Quota", "Interleaved", "Multi-start", "No exchange", "Exchange"], runs):
        if [int(r["epoch"]) for r in a] != list(range(125)):
            raise ValueError(f"Wrong epoch range for {name}")
        for key in ("start_s", "end_s", "cycles", "visible_beams", "offered_eligible_kbits"):
            np.testing.assert_allclose(series(a, key), series(runs[0], key))
        total = (series(a, "served_dl_kbits") + series(a, "served_ul_kbits")).sum()
        rate = total / (20 * series(a, "cycles").sum())
        rates.append(rate)
        times = series(a, "solve_ms") + series(a, "transition_ms")
        np.testing.assert_array_equal(times > series(a, "online_limit_ms"), series(a, "deadline_missed"))
        np.testing.assert_array_equal(series(a, "minimum_eligible_beam_pct") + 1e-7 >= 30,
                                      series(a, "service_floor_met"))
        rows.append([name, f"{rate:,.2f}", f"{total/1e6:,.2f}", f"{float(a[62]['net_mbps']):,.2f}",
                     pct(min(series(a, "minimum_eligible_beam_pct"))), int(sum(series(a, "service_floor_met"))),
                     f"{np.percentile(times,95):,.1f}", f"{max(times):,.1f}", int(sum(series(a, "deadline_missed")))])
    files["arc"] = table(rows)
    control, final = runs[-2:]
    if any(a["initial_source"] != b["initial_source"] for a, b in zip(control, final)):
        raise ValueError("Exchange arms are not paired")
    weights = series(final, "cycles")
    ub = series(final, "steady_goodput_upper_bound_mbps")
    demand = series(final, "offered_eligible_kbits") / (weights * 20)
    bound = np.average(ub, weights=weights)
    if np.any(series(final, "net_mbps") > ub + 1e-6):
        raise ValueError("Throughput exceeds airtime bound")
    metrics.update(PeakDL=int(max(series(final,"peak_active_dl"))),
                   PeakUL=int(max(series(final,"peak_active_ul"))),
                   ArcRate=rows[-1][1], ControlRate=rows[-2][1], QuotaRate=rows[0][1],
                   ExchangeGain=pct(gain(rates[-1], rates[-2])), QuotaGain=pct(gain(rates[-1], rates[0])),
                   MultiGain=pct(gain(rates[-1], rates[2])), ArcMin=rows[-1][4],
                   ArcMet=rows[-1][5], ArcLate=rows[-1][-1], ArcMax=rows[-1][-2],
                   ExchangeCount=f"{sum(int(r['exchanges_found']) for r in final):,}",
                   LowerCount=sum(float(r["minimum_eligible_beam_pct"]) < float(c["minimum_eligible_beam_pct"])
                                  for r, c in zip(final, control)),
                   IdleTime=f"{sum(series(final,'entry_idle_slots'))/8000:.3f}",
                   EarlyLatency=f"{float(final[1]['solve_ms'])+float(final[1]['transition_ms']):.1f}",
                   BoundRate=f"{bound:,.2f}", BoundShare=pct(100*rates[-1]/bound),
                   DemandRate=f"{np.average(demand, weights=weights):,.2f}",
                   DemandTies=int(sum(abs(ub-demand) <= 1e-6)))
    methods = dict(quota_greedy="Quota", interleaved_quota="Interleaved", multistart_quota="Multi-start",
                   service_lns="Service LNS", dynamic_barrier="No exchange", final_budgeted="Exchange")
    sens = read("sensitivity_313", 360)
    summary = read("sensitivity_summary", 72)
    cases = list(dict.fromkeys((r["dimension"], r["value"]) for r in sens))
    bases, variants = [], []
    labels = dict(base="Base", load="Load", m="$M$", c_ack=r"$\Cack$", interference_limit=r"$\IMax$",
                  gamma_min=r"$\gamma_{\min}$ (deg)", ssb_window="SSB (ms)")
    for dim, val in cases:
        subset = [r for r in sens if (r["dimension"], r["value"]) == (dim, val)]
        rates = []
        for method, title in methods.items():
            a = group(subset, method, 5)
            rate = mean(series(a, "net_mbps"))
            rates.append(rate)
            weak = series(a, "minimum_eligible_beam_pct")
            ms = mean(series(a, "solve_ms"))
            misses = int(sum(series(a, "deadline_missed")))
            admitted = int(sum(series(a, "admitted")))
            ref, = [r for r in summary if (r["dimension"], r["value"], r["method"]) == (dim, val, method)]
            np.testing.assert_allclose([rate, ms, misses, admitted/5], [float(ref[k]) for k in
                ("mean_net_mbps", "mean_solve_ms", "deadline_misses", "admitted_rate")])
            if dim == "base":
                bases.append([title, f"{rate:,.2f}", pct(mean(weak)), pct(min(weak)), f"{ms:,.1f}", admitted, misses])
        variants.append([labels[dim] + (" " + val if dim != "base" else ""), f"{rates[-1]:,.1f}",
                         f"{rates[-2]:,.1f}", f"{max(rates[:4]):,.1f}", pct(gain(rates[-1], max(rates[:4])),1),
                         pct(min(weak),1), admitted, misses])
    if len(variants) != 12:
        raise ValueError("Expected 12 sensitivity settings")
    files["representative"], files["sensitivity"] = table(bases), table(variants)
    metrics.update(SensitivityLate=sum(r[-1] for r in variants), SensitivityMet=sum(r[-2] for r in variants),
                   RepRate=bases[-1][1], RepTime=bases[-1][4])
    multi = read("multiseed_313", 27)
    stats, paired = [], []
    for m in ("multistart_quota", "service_lns", "final_budgeted"):
        a = sorted(group(multi, m, 9), key=lambda r: (r["value"], r["epoch"]))
        keys = [(r["value"],r["epoch"]) for r in a]
        if paired and keys != previous:
            raise ValueError("Unpaired multi-seed data")
        previous = keys
        net = series(a, "net_mbps")
        paired.append(net)
        weak = series(a, "minimum_eligible_beam_pct")
        stats.append([methods[m], int(sum(series(a,"admitted"))), f"{mean(net):,.1f}", f"{stdev(net):,.1f}",
                      pct(mean(weak)), pct(min(weak)), int(sum(series(a,"deadline_missed")))])
    files["multiseed"] = table(stats)
    metrics["PairedGain"] = pct(mean(gain(paired[2],np.maximum(paired[0],paired[1]))),1)
    plans = dict(conservative_full_cycle="Cycle aligned", fine_guard_1="Slot aligned",
                 min_silence_restore="Search and restore")
    transitions = read("transition_optimization", 9)
    reductions = []
    for pair in sorted(set(r["pair"] for r in transitions)):
        omitted = {r["method"]:int(r["omitted_ul"]) for r in transitions if r["pair"] == pair}
        if set(omitted) != set(plans):
            raise ValueError("Unmatched transition plans")
        reductions.append(-gain(omitted["min_silence_restore"], omitted["conservative_full_cycle"]))
    metrics.update(MinReduction=pct(min(reductions),1), MaxReduction=pct(max(reductions),1))
    files["transition"] = table([[r["pair"].replace(".0","").replace("->",r"$\to$"), plans[r["method"]],
                                  r["idle_slots"], r["omitted_dl"], r["omitted_ul"], r["feasible"],
                                  f"{float(r['solve_ms']):,.1f}"] for r in transitions])
    idle = [int(r["idle_slots"]) for r in transitions if r["method"] == "min_silence_restore"]
    metrics["SlotRange"] = f"{min(idle)}--{max(idle)}"
    exact = read("sensitivity_exact_small", 21)
    rows = []
    for scale in ("0.5","0.75","1.0"):
        a = {r["method"]:r for r in exact if r["value"] == scale}
        opt = a["exact_milp"]
        status = "Optimal" if "Optimal" in opt["milp_status"] else "Time limit"
        rows.append([f"{float(scale):.2f}", *[f"{float(a[m]['net_mbps']):.2f}" for m in methods],
                     f"{float(opt['net_mbps']):.2f}", f"{float(opt['upper_bound_obj'])/20:.2f}", status])
    files["exact"] = table(rows)
    metrics.update(SmallLow=rows[0][6], SmallLowOpt=rows[0][7],
                   SmallMedium=rows[1][6], SmallMediumOpt=rows[1][7])
    if any(r["admitted"] != "1" for r in exact):
        raise ValueError("Small-instance floor assertion failed")
    pricing = read("large_pass_pricing_bounds", 5)
    if {int(r["epoch"]) for r in pricing} != {7,33,62,91,117}:
        raise ValueError("Wrong pricing sample")
    for r in pricing:
        np.testing.assert_allclose(float(r["airtime_upper_mbps"]), ub[int(r["epoch"])])
    files["pricing"] = table([[r["epoch"], *[f"{float(r[k]):,.2f}" for k in
        ("airtime_upper_mbps","certified_upper_mbps","restricted_relaxation_mbps")], r["rounds"]] for r in pricing])
    robust = read("robustness_313", 48)
    mis = read("robustness_mismatch", 24)
    labels = dict(guard_margin="Guard (slots)", ta_bias="TA bias (slots)", interference_scale="Leakage factor")
    rows = []
    for param, value in dict.fromkeys((r["parameter"], r["value"]) for r in mis):
        subset = [r for r in robust if (r["parameter"], r["value"]) == (param,value)]
        base, final = [group(subset,m,3) for m in ("multistart_quota","final_budgeted")]
        failed = sum(1-int(r["nominal_feasible_on_perturbed"]) for r in mis if (r["parameter"],r["value"])==(param,value))
        rows.append([labels[param], value, failed, f"{mean(series(final,'net_mbps')):,.1f}",
                     pct(min(series(final,"minimum_eligible_beam_pct"))), f"{mean(series(base,'net_mbps')):,.1f}",
                     int(sum(series(final,"admitted")))])
    files["robustness"] = table(rows)
    def throughput(parameter, value):
        return mean(float(r["net_mbps"]) for r in robust if r["method"] == "final_budgeted"
                    and r["parameter"] == parameter and float(r["value"]) == value)
    metrics.update(GuardCost=pct(-gain(throughput("guard_margin",4), throughput("guard_margin",0)),1),
                   LeakCost=pct(-gain(throughput("interference_scale",1.1), throughput("interference_scale",1)),1))
    files["metrics"] = "".join("\\newcommand{\\" + key + "}{" + str(v) + "}\n" for key,v in metrics.items())
    out = ROOT / "generated"
    out.mkdir(exist_ok=True)
    for name, content in files.items():
        (out / (name+".tex")).write_text(content,encoding="utf-8")


if __name__ == "__main__":
    generate()
