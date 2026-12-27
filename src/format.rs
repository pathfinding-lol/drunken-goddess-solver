//! Human-readable text formatting for CLI output.
//!
//! Plain text, no colour codes: safe for every terminal and easy to pipe into a file.

use crate::types::{ChangeInfo, Outcomes, PlanNode, SolveOutput};

/// Format a probability `0.0..=1.0` as a percentage with one decimal.
///
/// Zero prints as `0%`, tiny non-zero values as `<0.1%`, non-finite values as `n/a`.
pub fn pct(x: f64) -> String {
    if !x.is_finite() {
        return "n/a".to_string();
    }
    let v = x * 100.0;
    if v <= 0.0 {
        return "0%".to_string();
    }
    if v < 0.05 {
        return "<0.1%".to_string();
    }
    format!("{v:.1}%")
}

fn outcomes_line(o: &Outcomes) -> String {
    format!(
        "Win now {} (overkill {}) | Bust {} | Draw {} | Continue {}",
        pct(o.win_now),
        pct(o.overkill),
        pct(o.bust),
        pct(o.draw),
        pct(o.cont)
    )
}

pub fn format_outcomes(o: &Outcomes) -> String {
    outcomes_line(o)
}

const MAX_PLAN_NODES: usize = 160;
const MAX_PLAN_DEPTH: usize = 10;

fn push_plan(
    out: &mut String,
    node: &PlanNode,
    depth: usize,
    prob: f64,
    is_root: bool,
    counter: &mut usize,
    truncated: &mut bool,
) {
    if *truncated {
        return;
    }
    if *counter >= MAX_PLAN_NODES || depth > MAX_PLAN_DEPTH {
        *truncated = true;
        return;
    }
    *counter += 1;

    let indent = "  ".repeat(depth);
    let prefix = if is_root { "" } else { "- " };
    let mut line = format!("{indent}{prefix}{}", node.label);
    if !is_root {
        line.push_str(&format!("  (probability {})", pct(prob)));
    }
    line.push_str(&format!("  [EV {}]", pct(node.ev)));
    out.push_str(&line);
    out.push('\n');

    if let Some(o) = &node.outcomes {
        out.push_str(&format!("{indent}    outcomes: {}\n", outcomes_line(o)));
    }

    for child in &node.children {
        let child_prob = if child.prob.is_finite() && child.prob > 0.0 {
            prob * child.prob
        } else {
            prob
        };
        push_plan(out, child, depth + 1, child_prob, false, counter, truncated);
        if *truncated {
            break;
        }
    }
    if is_root && *truncated {
        out.push_str("  ... (plan tree truncated; see the JSON output for the full policy)\n");
    }
}

fn format_change(out: &mut String, c: &ChangeInfo) {
    out.push_str("\nCHANGE (Lock in vs Change)\n");
    let verdict = match c.verdict.as_str() {
        "change" => "CHANGE",
        "lock" => "LOCK IN",
        _ => "CANNOT CHANGE",
    };
    let change_ev = c
        .change_ev
        .map(pct)
        .unwrap_or_else(|| "n/a".to_string());
    out.push_str(&format!(
        "  verdict: {verdict}  (lock in {} vs change {})\n",
        pct(c.lock_ev),
        change_ev
    ));
    out.push_str(&format!(
        "  free Changes left: {} | next Change cost: {} coins\n",
        c.free_left, c.next_cost
    ));
    if !c.shelves.is_empty() {
        out.push_str("  shelf odds after a Change:\n");
        for s in &c.shelves {
            let label = s.shelf.join(" ");
            out.push_str(&format!(
                "    {:<28} {:>7}  -> lock EV {}\n",
                label,
                pct(s.prob),
                pct(s.lock_ev)
            ));
        }
    }
    if !c.note.is_empty() {
        out.push_str(&format!("  note: {}\n", c.note));
    }
}

/// Render a full solve result as readable text.
pub fn format_solve(out: &SolveOutput) -> String {
    let mut s = String::new();
    s.push_str(&format!("{} {} - turn analysis\n", out.solver, out.version));
    s.push_str(&format!("Round win chance: {}\n", pct(out.ev)));
    s.push_str(&format!("Outcomes: {}\n", outcomes_line(&out.outcomes)));

    if !out.actions.is_empty() {
        s.push_str("\nTOP ACTIONS\n");
        for (i, a) in out.actions.iter().take(10).enumerate() {
            let mut line = format!("  {:>2}. {:<34} {:>7}", i + 1, a.label, pct(a.ev));
            if let Some(detail) = &a.detail {
                if !detail.is_empty() {
                    line.push_str(&format!("  ({detail})"));
                }
            }
            s.push_str(&line);
            s.push('\n');
        }
        if out.actions.len() > 10 {
            s.push_str(&format!("  ... and {} more actions in the JSON output\n", out.actions.len() - 10));
        }
    }

    s.push_str("\nRECOMMENDED LINE\n");
    let mut counter = 0usize;
    let mut truncated = false;
    push_plan(&mut s, &out.plan, 0, 1.0, true, &mut counter, &mut truncated);

    if let Some(c) = &out.change {
        format_change(&mut s, c);
    }

    if !out.warnings.is_empty() {
        s.push_str("\nWARNINGS\n");
        for w in &out.warnings {
            s.push_str(&format!("  - {w}\n"));
        }
    }
    s
}
