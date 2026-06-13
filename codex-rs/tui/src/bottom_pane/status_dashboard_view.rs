//! Live, interactive `/status` dashboard rendered as a [`BottomPaneView`].
//!
//! Unlike the static `/status` history cell, this overlay owns the keyboard and
//! redraws on a timer (see [`BottomPaneView::next_frame_delay`]). That lets the
//! session duration counter, spinner frames, and the token burn sparkline tick
//! in real time while the panel is open.
//!
//! Live data is shared with `ChatWidget` through an `Rc<RefCell<_>>`: the widget
//! rebuilds [`StatusDashboardData`] each draw (while the panel is the active
//! view) and this view reads the latest snapshot every frame. Selection and
//! expansion state live on the view itself, so they survive those refreshes.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;
use std::time::Instant;

use crossterm::event::KeyCode;
use crossterm::event::KeyEvent;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Stylize;
use ratatui::text::Line;
use ratatui::text::Span;
use ratatui::widgets::Paragraph;
use ratatui::widgets::Widget;
use unicode_width::UnicodeWidthStr;

use crate::render::renderable::Renderable;

use super::CancellationEvent;
use super::bottom_pane_view::BottomPaneView;
use super::bottom_pane_view::ViewCompletion;

/// Stable identifier so `ChatWidget` can detect when the dashboard is the active
/// view and push live refreshes into it.
pub(crate) const STATUS_DASHBOARD_VIEW_ID: &str = "status_dashboard";

/// Frame cadence while the dashboard is open. Drives the duration counter, the
/// braille spinner, and the live token sparkline.
const FRAME_INTERVAL: Duration = Duration::from_millis(100);

/// Braille dot-spinner frames, matching the terminal-title / exec-cell spinner.
const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Sparkline ramp from empty to full.
const SPARK_RAMP: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Maximum token samples retained for the burn sparkline.
const MAX_SAMPLES: usize = 48;

/// Minimum spacing between token samples used for the sparkline.
const SAMPLE_INTERVAL: Duration = Duration::from_secs(1);

type SpanLine = Vec<Span<'static>>;

/// A single rate-limit window row.
#[derive(Clone, Debug)]
pub(crate) struct RateLimitRow {
    pub label: String,
    pub percent_used: f64,
    pub reset: Option<String>,
}

/// A background task entry sourced from `/ps`-style unified exec processes.
#[derive(Clone, Debug)]
pub(crate) struct BackgroundTaskRow {
    pub name: String,
    pub running: bool,
}

/// The active goal, if any.
#[derive(Clone, Debug)]
pub(crate) struct GoalRow {
    pub objective: String,
    pub tokens_used: i64,
    pub token_budget: Option<i64>,
    pub time_used_seconds: i64,
    pub status: String,
}

/// Live snapshot rendered by the dashboard. Rebuilt by `ChatWidget` each frame.
#[derive(Clone, Debug, Default)]
pub(crate) struct StatusDashboardData {
    /// Short session label, e.g. `codex · 019da3f1`.
    pub session_label: String,
    pub model: String,
    pub reasoning_effort: Option<String>,
    pub collaboration_mode: Option<String>,
    pub fast_mode: bool,
    pub context_percent_used: Option<u8>,
    pub context_tokens: i64,
    pub context_window: Option<i64>,
    pub working_status: Option<String>,
    pub is_task_running: bool,
    pub total_tokens: i64,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub rate_limits: Vec<RateLimitRow>,
    pub background_tasks: Vec<BackgroundTaskRow>,
    pub goal: Option<GoalRow>,
}

pub(crate) struct StatusDashboardView {
    data: Rc<RefCell<StatusDashboardData>>,
    session_started_at: Instant,
    /// Selected navigable row. With routines unimplemented the only navigable
    /// row is the goal (index 0), but the framework is kept for future rows.
    selected: usize,
    /// Whether the selected goal row's detail is expanded.
    expanded: bool,
    complete: bool,
    /// Recent total-token samples for the burn sparkline.
    samples: RefCell<Vec<i64>>,
    last_sample_at: RefCell<Instant>,
}

impl StatusDashboardView {
    pub(crate) fn new(
        data: Rc<RefCell<StatusDashboardData>>,
        session_started_at: Instant,
    ) -> Self {
        let now = Instant::now();
        let initial_total = data.borrow().total_tokens;
        Self {
            data,
            session_started_at,
            selected: 0,
            expanded: false,
            complete: false,
            samples: RefCell::new(vec![initial_total]),
            last_sample_at: RefCell::new(now),
        }
    }

    /// Number of navigable rows. Only the goal row is navigable today.
    fn navigable_len(&self) -> usize {
        usize::from(self.data.borrow().goal.is_some())
    }

    fn move_selection(&mut self, delta: isize) {
        let len = self.navigable_len();
        if len == 0 {
            return;
        }
        let max = len - 1;
        let next = (self.selected as isize + delta).clamp(0, max as isize);
        self.selected = next as usize;
    }

    /// Capture a token sample at most once per [`SAMPLE_INTERVAL`].
    fn maybe_sample(&self, now: Instant) {
        if now.duration_since(*self.last_sample_at.borrow()) < SAMPLE_INTERVAL {
            return;
        }
        *self.last_sample_at.borrow_mut() = now;
        let total = self.data.borrow().total_tokens;
        let mut samples = self.samples.borrow_mut();
        samples.push(total);
        let len = samples.len();
        if len > MAX_SAMPLES {
            samples.drain(0..len - MAX_SAMPLES);
        }
    }

    /// Per-minute burn rate derived from the most recent samples.
    fn burn_per_min(&self) -> i64 {
        let samples = self.samples.borrow();
        if samples.len() < 2 {
            return 0;
        }
        let first = *samples.first().unwrap_or(&0);
        let last = *samples.last().unwrap_or(&0);
        let intervals = (samples.len() - 1) as i64;
        let elapsed_secs = intervals.max(1) * SAMPLE_INTERVAL.as_secs() as i64;
        let delta = (last - first).max(0);
        if elapsed_secs == 0 {
            0
        } else {
            delta * 60 / elapsed_secs
        }
    }

    fn build_lines(&self, width: u16, now: Instant) -> Vec<Line<'static>> {
        self.maybe_sample(now);
        let data = self.data.borrow();
        let total = width as usize;
        // Fall back to a compact message when there is not enough room for the
        // two-column grid plus borders.
        if total < 24 {
            return vec![Line::from("/status — widen the terminal".dim())];
        }

        let elapsed = now.saturating_duration_since(self.session_started_at);
        let duration = format_hms(elapsed.as_secs());
        let spinner = SPINNER_FRAMES[(elapsed.as_millis() / 100 % 10) as usize];

        let inner = total - 4; // content width inside the outer card
        let stacked = inner < 56;

        let mut grid: Vec<SpanLine> = Vec::new();

        let session_body = self.session_body(&data, &duration, spinner);
        let token_body = self.token_body(&data);
        let rate_body = self.rate_limits_body(&data);
        let (tasks_title, tasks_body) = self.tasks_panel(&data, spinner);

        if stacked {
            grid.extend(panel("Session", session_body, inner));
            grid.extend(panel("Token spend", token_body, inner));
            grid.extend(panel("Rate limits", rate_body, inner));
            grid.extend(panel(&tasks_title, tasks_body, inner));
        } else {
            let gutter = 2usize;
            let left_w = (inner - gutter) / 2;
            let right_w = inner - gutter - left_w;
            grid.extend(two_col(
                ("Session", session_body, left_w),
                ("Token spend", token_body, right_w),
                gutter,
            ));
            grid.extend(two_col(
                ("Rate limits", rate_body, left_w),
                (&tasks_title, tasks_body, right_w),
                gutter,
            ));
        }

        let goal_body = self.goal_body(&data, inner);
        grid.extend(panel("Goal", goal_body, inner));

        // Assemble the outer rounded card around the grid.
        let mut out: Vec<Line<'static>> = Vec::with_capacity(grid.len() + 3);
        out.push(self.top_border(&data, &duration, total));
        for line in grid {
            out.push(wrap_outer(line, inner));
        }
        out.push(wrap_outer(self.footer(&data, inner), inner));
        out.push(Line::from(
            format!("╰{}╯", "─".repeat(total.saturating_sub(2))).dim(),
        ));
        out
    }

    fn top_border(
        &self,
        data: &StatusDashboardData,
        duration: &str,
        total: usize,
    ) -> Line<'static> {
        let left = "╭─ /status ".to_string();
        let label = if data.session_label.is_empty() {
            format!("{duration} ")
        } else {
            format!("{} · {duration} ", data.session_label)
        };
        let right = format!(" {label}─╮");
        let used = UnicodeWidthStr::width(left.as_str()) + UnicodeWidthStr::width(right.as_str());
        let fill = total.saturating_sub(used);
        Line::from(format!("{left}{}{right}", "─".repeat(fill)).dim())
    }

    fn footer(&self, data: &StatusDashboardData, inner: usize) -> SpanLine {
        let mut spans: SpanLine = Vec::new();
        if data.goal.is_some() {
            spans.push("↑↓".cyan());
            spans.push(" navigate   ".dim());
            spans.push("enter".cyan());
            spans.push(if self.expanded {
                " collapse   ".dim()
            } else {
                " expand   ".dim()
            });
        }
        spans.push("esc".cyan());
        spans.push(" close".dim());
        // Right-align the live indicator.
        let used: usize = spans
            .iter()
            .map(|s| UnicodeWidthStr::width(s.content.as_ref()))
            .sum();
        let live = "● live";
        let pad = inner.saturating_sub(used + UnicodeWidthStr::width(live));
        spans.push(Span::raw(" ".repeat(pad)));
        spans.push("● ".green());
        spans.push("live".dim());
        spans
    }

    fn session_body(
        &self,
        data: &StatusDashboardData,
        duration: &str,
        spinner: &str,
    ) -> Vec<SpanLine> {
        let mut body: Vec<SpanLine> = Vec::new();

        let mut dur_line = field("Duration");
        dur_line.push(Span::raw(duration.to_string()));
        body.push(dur_line);

        let mut model_line = field("Model");
        let mut model_text = data.model.clone();
        if let Some(effort) = &data.reasoning_effort {
            model_text.push(' ');
            model_text.push_str(effort);
        }
        model_line.push(Span::raw(model_text));
        if let Some(mode) = &data.collaboration_mode {
            model_line.push(Span::raw("  "));
            model_line.push(mode.clone().dim());
        }
        if data.fast_mode {
            model_line.push(Span::raw("  "));
            model_line.push("fast".magenta());
        }
        body.push(model_line);

        let mut ctx_line = field("Context");
        if let Some(pct_used) = data.context_percent_used {
            ctx_line.push(gauge_span(f64::from(pct_used) / 100.0, 12));
            ctx_line.push(Span::raw(format!(" {pct_used}%")));
            if let Some(window) = data.context_window {
                ctx_line.push(
                    format!(
                        "  {}/{}",
                        format_tokens(data.context_tokens),
                        format_tokens(window)
                    )
                    .dim(),
                );
            }
        } else {
            ctx_line.push("—".dim());
        }
        body.push(ctx_line);

        if data.is_task_running {
            let mut work = field("Working");
            work.push(spinner.to_string().cyan());
            work.push(Span::raw(" "));
            let detail = data
                .working_status
                .clone()
                .unwrap_or_else(|| "working".to_string());
            work.push(detail.dim());
            body.push(work);
        }

        body
    }

    fn token_body(&self, data: &StatusDashboardData) -> Vec<SpanLine> {
        let mut body: Vec<SpanLine> = Vec::new();

        body.push(vec![
            format_tokens(data.total_tokens).bold(),
            " tokens   ".dim(),
            "this session".dim(),
        ]);

        body.push(vec![
            sparkline(&self.samples.borrow(), 12).green(),
            "  burn/min".dim(),
        ]);

        body.push(vec![
            "↑ ".green(),
            Span::raw(format_tokens(data.input_tokens)),
            " in    ".dim(),
            "↓ ".into(),
            Span::raw(format_tokens(data.output_tokens)),
            " out".dim(),
        ]);

        body.push(vec![
            "~ ".dim(),
            Span::raw(format!("{}/min", format_tokens(self.burn_per_min()))),
        ]);

        body
    }

    fn rate_limits_body(&self, data: &StatusDashboardData) -> Vec<SpanLine> {
        if data.rate_limits.is_empty() {
            return vec![vec!["no rate-limit data yet".dim()]];
        }
        let mut body: Vec<SpanLine> = Vec::new();
        let label_w = data
            .rate_limits
            .iter()
            .map(|r| UnicodeWidthStr::width(r.label.as_str()))
            .max()
            .unwrap_or(0);
        let mut resets: Vec<String> = Vec::new();
        for row in &data.rate_limits {
            let pct = row.percent_used.clamp(0.0, 100.0);
            let mut line: SpanLine = Vec::new();
            line.push(format!("{:<width$} ", row.label, width = label_w).dim());
            line.push(gauge_span(pct / 100.0, 12));
            line.push(Span::raw(format!(" {pct:.0}%")));
            body.push(line);
            if let Some(reset) = &row.reset {
                resets.push(format!("{} {reset}", row.label));
            }
        }
        if !resets.is_empty() {
            body.push(vec![format!("resets {}", resets.join(" · ")).dim()]);
        }
        body
    }

    fn tasks_panel(
        &self,
        data: &StatusDashboardData,
        spinner: &str,
    ) -> (String, Vec<SpanLine>) {
        let running = data.background_tasks.iter().filter(|t| t.running).count();
        let title = if data.background_tasks.is_empty() {
            "Background tasks".to_string()
        } else {
            format!("Background tasks · {running} running")
        };
        if data.background_tasks.is_empty() {
            return (title, vec![vec!["none running".dim()]]);
        }
        let name_w = data
            .background_tasks
            .iter()
            .map(|t| UnicodeWidthStr::width(t.name.as_str()))
            .max()
            .unwrap_or(0)
            .min(20);
        let mut body: Vec<SpanLine> = Vec::new();
        for task in &data.background_tasks {
            let name = truncate(&task.name, name_w);
            let mut line: SpanLine = Vec::new();
            line.push(Span::raw(format!("{name:<name_w$} ")));
            if task.running {
                line.push(spinner.to_string().cyan());
                line.push(" running".dim());
            } else {
                line.push("✔".green());
                line.push(" finished".dim());
            }
            body.push(line);
        }
        (title, body)
    }

    fn goal_body(&self, data: &StatusDashboardData, inner: usize) -> Vec<SpanLine> {
        let Some(goal) = &data.goal else {
            return vec![vec!["No active goal — /goal to set one".dim()]];
        };
        let selected = self.selected == 0;
        let marker = if selected { "❯ " } else { "  " };
        let marker_span: Span<'static> = if selected {
            marker.cyan().bold()
        } else {
            marker.dim()
        };

        let mut body: Vec<SpanLine> = Vec::new();

        let obj_avail = inner.saturating_sub(2 + 12);
        let mut obj_line: SpanLine = vec![marker_span.clone()];
        obj_line.push("Objective  ".dim());
        let obj_text = truncate(&goal.objective, obj_avail);
        if selected {
            obj_line.push(obj_text.cyan().bold());
        } else {
            obj_line.push(Span::raw(obj_text));
        }
        body.push(obj_line);

        let mut prog_line: SpanLine = vec![Span::raw("  ")];
        prog_line.push("Progress   ".dim());
        if let Some(budget) = goal.token_budget {
            let frac = if budget > 0 {
                (goal.tokens_used as f64 / budget as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            prog_line.push(gauge_span(frac, 18));
            prog_line.push(Span::raw(format!(" {:.0}%   ", frac * 100.0)));
            prog_line.push(
                format!(
                    "({} / {})",
                    format_tokens(goal.tokens_used),
                    format_tokens(budget)
                )
                .dim(),
            );
        } else {
            prog_line.push(format!("{} tokens", format_tokens(goal.tokens_used)).dim());
        }
        body.push(prog_line);

        let mut meta_line: SpanLine = vec![Span::raw("  ")];
        meta_line.push("Time ".dim());
        meta_line.push(Span::raw(format_elapsed(goal.time_used_seconds)));
        meta_line.push(" · Status ".dim());
        meta_line.push(Span::raw(goal.status.clone()));
        body.push(meta_line);

        if selected && self.expanded {
            body.push(vec![
                "  │ ".dim(),
                "Objective".dim(),
                Span::raw(format!("  {}", goal.objective)),
            ]);
            body.push(vec![
                "  │ ".dim(),
                "Tokens".dim(),
                Span::raw(format!(
                    "     {} used",
                    format_tokens(goal.tokens_used)
                )),
            ]);
            body.push(vec![
                "  └ ".dim(),
                "Elapsed".dim(),
                Span::raw(format!("    {}", format_elapsed(goal.time_used_seconds))),
            ]);
        }

        body
    }
}

impl BottomPaneView for StatusDashboardView {
    fn handle_key_event(&mut self, key_event: KeyEvent) {
        match key_event.code {
            KeyCode::Up => self.move_selection(-1),
            KeyCode::Down => self.move_selection(1),
            KeyCode::Enter if self.navigable_len() > 0 => {
                self.expanded = !self.expanded;
            }
            KeyCode::Esc => {
                if self.expanded {
                    self.expanded = false;
                } else {
                    self.complete = true;
                }
            }
            _ => {}
        }
    }

    fn is_complete(&self) -> bool {
        self.complete
    }

    fn completion(&self) -> Option<ViewCompletion> {
        self.complete.then_some(ViewCompletion::Cancelled)
    }

    fn view_id(&self) -> Option<&'static str> {
        Some(STATUS_DASHBOARD_VIEW_ID)
    }

    fn selected_index(&self) -> Option<usize> {
        Some(self.selected)
    }

    /// Route Esc through `handle_key_event` so it can collapse before closing.
    fn prefer_esc_to_handle_key_event(&self) -> bool {
        true
    }

    fn on_ctrl_c(&mut self) -> CancellationEvent {
        self.complete = true;
        CancellationEvent::Handled
    }

    fn next_frame_delay(&self) -> Option<Duration> {
        (!self.complete).then_some(FRAME_INTERVAL)
    }
}

impl Renderable for StatusDashboardView {
    fn render(&self, area: Rect, buf: &mut Buffer) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let lines = self.build_lines(area.width, Instant::now());
        Paragraph::new(lines).render(area, buf);
    }

    fn desired_height(&self, width: u16) -> u16 {
        self.build_lines(width, Instant::now()).len() as u16
    }
}

// ---------------------------------------------------------------------------
// Rendering helpers
// ---------------------------------------------------------------------------

/// Fixed-width dim label span for a `Session`-style field row.
fn field(label: &str) -> SpanLine {
    vec![format!("{label:<9} ").dim()]
}

fn span_line_width(spans: &[Span<'static>]) -> usize {
    spans
        .iter()
        .map(|s| UnicodeWidthStr::width(s.content.as_ref()))
        .sum()
}

/// Wrap a grid line in the outer card border: `│ {line} │`.
fn wrap_outer(mut line: SpanLine, inner: usize) -> Line<'static> {
    let used = span_line_width(&line);
    let mut spans: SpanLine = Vec::with_capacity(line.len() + 3);
    spans.push("│ ".dim());
    spans.append(&mut line);
    if used < inner {
        spans.push(Span::raw(" ".repeat(inner - used)));
    }
    spans.push(" │".dim());
    Line::from(spans)
}

/// Build a single bordered sub-panel of exact `width` columns.
fn panel(title: &str, body: Vec<SpanLine>, width: usize) -> Vec<SpanLine> {
    let width = width.max(6);
    let content_w = width - 4;
    let mut out: Vec<SpanLine> = Vec::with_capacity(body.len() + 2);

    let prefix = format!("┌─ {title} ");
    let used = UnicodeWidthStr::width(prefix.as_str());
    let dashes = width.saturating_sub(used + 1);
    out.push(vec![format!("{prefix}{}┐", "─".repeat(dashes)).dim()]);

    for line in body {
        let used = span_line_width(&line);
        let mut spans: SpanLine = Vec::with_capacity(line.len() + 3);
        spans.push("│ ".dim());
        let mut line = clamp_line(line, content_w);
        let used = used.min(content_w);
        spans.append(&mut line);
        if used < content_w {
            spans.push(Span::raw(" ".repeat(content_w - used)));
        }
        spans.push(" │".dim());
        out.push(spans);
    }

    out.push(vec![format!("└{}┘", "─".repeat(width - 2)).dim()]);
    out
}

/// Render two panels side by side with `gutter` blank columns between them.
fn two_col(
    left: (&str, Vec<SpanLine>, usize),
    right: (&str, Vec<SpanLine>, usize),
    gutter: usize,
) -> Vec<SpanLine> {
    let (lt, mut lb, lw) = left;
    let (rt, mut rb, rw) = right;
    let height = lb.len().max(rb.len());
    while lb.len() < height {
        lb.push(Vec::new());
    }
    while rb.len() < height {
        rb.push(Vec::new());
    }
    let left_panel = panel(lt, lb, lw);
    let right_panel = panel(rt, rb, rw);

    left_panel
        .into_iter()
        .zip(right_panel)
        .map(|(mut l, mut r)| {
            let mut spans: SpanLine = Vec::with_capacity(l.len() + r.len() + 1);
            spans.append(&mut l);
            spans.push(Span::raw(" ".repeat(gutter)));
            spans.append(&mut r);
            spans
        })
        .collect()
}

/// Truncate a span line to `max_width` display columns, dropping overflow.
fn clamp_line(line: SpanLine, max_width: usize) -> SpanLine {
    let mut used = 0usize;
    let mut out: SpanLine = Vec::with_capacity(line.len());
    for span in line {
        if used >= max_width {
            break;
        }
        let w = UnicodeWidthStr::width(span.content.as_ref());
        if used + w <= max_width {
            used += w;
            out.push(span);
            continue;
        }
        let style = span.style;
        let mut truncated = String::new();
        let mut tw = 0usize;
        for ch in span.content.chars() {
            let cw = UnicodeWidthStr::width(ch.to_string().as_str());
            if used + tw + cw > max_width {
                break;
            }
            truncated.push(ch);
            tw += cw;
        }
        if !truncated.is_empty() {
            out.push(Span::styled(truncated, style));
        }
        break;
    }
    out
}

/// Build a `█`/`░` gauge span of `width` cells for `frac` in `[0, 1]`.
fn gauge_span(frac: f64, width: usize) -> Span<'static> {
    let frac = frac.clamp(0.0, 1.0);
    let filled = (frac * width as f64).round() as usize;
    let filled = filled.min(width);
    let mut s = String::with_capacity(width * 3);
    for _ in 0..filled {
        s.push('█');
    }
    for _ in filled..width {
        s.push('░');
    }
    Span::raw(s)
}

/// Build a sparkline string from a series of cumulative samples by charting the
/// per-step deltas. Returns `width` cells, right-aligned to the latest samples.
fn sparkline(samples: &[i64], width: usize) -> String {
    if samples.len() < 2 || width == 0 {
        return " ".repeat(width);
    }
    let deltas: Vec<i64> = samples.windows(2).map(|w| (w[1] - w[0]).max(0)).collect();
    let tail = if deltas.len() > width {
        &deltas[deltas.len() - width..]
    } else {
        &deltas[..]
    };
    let max = tail.iter().copied().max().unwrap_or(0);
    let mut out = String::with_capacity(width);
    let lead = width.saturating_sub(tail.len());
    for _ in 0..lead {
        out.push(' ');
    }
    for &d in tail {
        if max == 0 {
            out.push(SPARK_RAMP[0]);
        } else {
            let idx = ((d as f64 / max as f64) * (SPARK_RAMP.len() - 1) as f64).round() as usize;
            out.push(SPARK_RAMP[idx.min(SPARK_RAMP.len() - 1)]);
        }
    }
    out
}

/// Compact token formatter, e.g. `48.4K`.
fn format_tokens(value: i64) -> String {
    crate::status::format_tokens_compact(value)
}

/// `HH:MM:SS` duration.
fn format_hms(total_secs: u64) -> String {
    let h = total_secs / 3600;
    let m = (total_secs % 3600) / 60;
    let s = total_secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

/// Human elapsed like `1h 12m` / `12m` / `45s`.
fn format_elapsed(total_secs: i64) -> String {
    let total = total_secs.max(0);
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}h {m}m")
    } else if m > 0 {
        format!("{m}m")
    } else {
        format!("{s}s")
    }
}

/// Truncate to `max` display columns with an ellipsis when shortened.
fn truncate(text: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    if UnicodeWidthStr::width(text) <= max {
        return text.to_string();
    }
    let mut out = String::new();
    let mut used = 0usize;
    for ch in text.chars() {
        let cw = UnicodeWidthStr::width(ch.to_string().as_str());
        if used + cw + 1 > max {
            break;
        }
        out.push(ch);
        used += cw;
    }
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use insta::assert_snapshot;

    fn sample_data() -> StatusDashboardData {
        StatusDashboardData {
            session_label: "codex · 019da3f1".to_string(),
            model: "gpt-5.5 high".to_string(),
            reasoning_effort: None,
            collaboration_mode: None,
            fast_mode: true,
            context_percent_used: Some(72),
            context_tokens: 50_400,
            context_window: Some(272_000),
            working_status: Some("editing diff".to_string()),
            is_task_running: true,
            total_tokens: 48_400,
            input_tokens: 31_300,
            output_tokens: 17_100,
            rate_limits: vec![
                RateLimitRow {
                    label: "5h".to_string(),
                    percent_used: 64.0,
                    reset: Some("09:25".to_string()),
                },
                RateLimitRow {
                    label: "weekly".to_string(),
                    percent_used: 88.0,
                    reset: Some("in 6d".to_string()),
                },
            ],
            background_tasks: vec![
                BackgroundTaskRow {
                    name: "build".to_string(),
                    running: true,
                },
                BackgroundTaskRow {
                    name: "tests".to_string(),
                    running: true,
                },
                BackgroundTaskRow {
                    name: "lint".to_string(),
                    running: false,
                },
            ],
            goal: Some(GoalRow {
                objective: "Ship the interactive /status dashboard".to_string(),
                tokens_used: 50_400,
                token_budget: Some(80_000),
                time_used_seconds: 4_320,
                status: "active".to_string(),
            }),
        }
    }

    /// Render at a fixed `now` so the duration counter and spinner frame are
    /// deterministic. Passing `now == session_started_at` yields `00:00:00` and
    /// spinner frame 0.
    fn render_lines(view: &StatusDashboardView, width: u16, now: Instant) -> String {
        let lines = view.build_lines(width, now);
        let height = lines.len() as u16;
        let area = Rect::new(0, 0, width, height);
        let mut buf = Buffer::empty(area);
        Paragraph::new(lines).render(area, &mut buf);
        (0..area.height)
            .map(|row| {
                (0..area.width)
                    .map(|col| {
                        let s = buf[(area.x + col, area.y + row)].symbol();
                        if s.is_empty() { " " } else { s }.to_string()
                    })
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn fixed_view() -> (StatusDashboardView, Instant) {
        let started = Instant::now();
        let data = Rc::new(RefCell::new(sample_data()));
        let view = StatusDashboardView::new(data, started);
        (view, started)
    }

    #[test]
    fn renders_two_column_grid() {
        let (view, started) = fixed_view();
        assert_snapshot!(
            "status_dashboard_grid",
            render_lines(&view, /*width*/ 80, started)
        );
    }

    #[test]
    fn expands_goal_detail_on_enter() {
        let (mut view, started) = fixed_view();
        view.handle_key_event(KeyEvent::from(KeyCode::Enter));
        assert!(view.expanded);
        let rendered = render_lines(&view, /*width*/ 80, started);
        assert!(rendered.contains("Elapsed"));
    }

    #[test]
    fn esc_collapses_then_closes() {
        let (mut view, _started) = fixed_view();
        view.handle_key_event(KeyEvent::from(KeyCode::Enter));
        assert!(view.expanded);
        view.handle_key_event(KeyEvent::from(KeyCode::Esc));
        assert!(!view.expanded);
        assert!(!view.is_complete());
        view.handle_key_event(KeyEvent::from(KeyCode::Esc));
        assert!(view.is_complete());
    }
}
