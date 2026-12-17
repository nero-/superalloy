pub mod ui;

use std::collections::HashMap;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use chrono::Utc;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::cli::{AggMode, Cli, Profile, RunConfig, SuiteKind};
use crate::client::ForgeClient;
use crate::compare;
use crate::discord;
use crate::discovery::{DiscoveryOptions, discover_instances};
use crate::models::{
    ClinkReport, ClusterTopology, DecodeCellResult, DeepContextDecodePoint, DiscoveredInstance,
    EvalProfileResult, ForgeMetrics, LiveSnapshot, MixedSuiteResult, PrefillPointResult,
    PrefixCacheCheckResult, SmokeCheckResult, SpeedBenchResult, ToolEvalResult,
};
use crate::suites::{SuiteEvent, run_all_suites};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Overview,
    Smoke,
    Prefill,
    Decode,
    Mixed,
    Topology,
    Compare,
    Evals,
}

impl Tab {
    pub const ALL: [Tab; 8] = [
        Tab::Overview,
        Tab::Smoke,
        Tab::Prefill,
        Tab::Decode,
        Tab::Mixed,
        Tab::Topology,
        Tab::Compare,
        Tab::Evals,
    ];

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|&t| t == self).unwrap_or(0)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Smoke => "Smoke",
            Self::Prefill => "Prefill",
            Self::Decode => "Decode",
            Self::Mixed => "Mixed",
            Self::Topology => "Topology",
            Self::Compare => "Compare",
            Self::Evals => "Evals",
        }
    }

    pub fn next(self) -> Self {
        Self::ALL[(self.index() + 1) % Self::ALL.len()]
    }

    pub fn prev(self) -> Self {
        Self::ALL[(self.index() + Self::ALL.len() - 1) % Self::ALL.len()]
    }
}

#[derive(Default)]
pub struct InstanceViewState {
    pub status_message: String,
    pub smoke_checks: Vec<SmokeCheckResult>,
    pub prefill_points: Vec<PrefillPointResult>,
    pub prefix_cache_check: Option<PrefixCacheCheckResult>,
    pub deep_context_points: Vec<DeepContextDecodePoint>,
    pub decode_cells: Vec<DecodeCellResult>,
    pub mixed_result: Option<MixedSuiteResult>,
    pub eval_results: Vec<EvalProfileResult>,
    pub tool_eval_result: Option<ToolEvalResult>,
    pub speed_bench_result: Option<SpeedBenchResult>,
    pub live_topology: Option<ClusterTopology>,
    pub live_metrics: Option<ForgeMetrics>,
    pub last_report: Option<ClinkReport>,
    pub last_saved_path: Option<String>,
    pub logs: Vec<String>,
    pub live: Option<LiveSnapshot>,
    pub live_tok_history: Vec<u64>,
    pub live_steps_history: Vec<u64>,
    pub run_started_at: Option<Instant>,
}

impl InstanceViewState {
    pub fn for_instance(inst: &DiscoveredInstance) -> Self {
        let model = inst
            .model
            .as_ref()
            .map(|m| m.id.as_str())
            .unwrap_or("<unknown>");
        Self {
            status_message: format!("Ready on {} ({model})", inst.base_url),
            live_topology: Some(inst.topology.clone()),
            live_metrics: inst.initial_metrics.clone(),
            ..Default::default()
        }
    }

    pub fn push_log(&mut self, msg: String) {
        self.logs.push(msg);
        if self.logs.len() > 200 {
            self.logs.drain(..self.logs.len() - 200);
        }
    }
}

enum BgMessage {
    Discovered(Vec<DiscoveredInstance>),
    Suite(String, SuiteEvent),
    LivePoll(String, Option<ForgeMetrics>, Option<ClusterTopology>),
}

pub struct App {
    pub cli: Cli,
    pub tab: Tab,
    pub profile: Profile,
    pub agg_mode: AggMode,
    pub thinking_mode: u8, // 0=auto64, 1=uncap, 2=no-think
    pub instances: Vec<DiscoveredInstance>,
    pub selected_idx: usize,
    pub views: HashMap<String, InstanceViewState>,
    pub running_url: Option<String>,
    pub active_cancel: Option<CancellationToken>,
    pub baseline_report: Option<ClinkReport>,
    pub modal_markdown: Option<String>,
    pub modal_scroll: u16,
    pub banner_note: String,
    pub should_quit: bool,
}

impl App {
    fn new(cli: Cli, baseline: Option<ClinkReport>) -> Self {
        let profile = cli.profile;
        let agg_mode = cli.agg_mode;
        let thinking_mode = if cli.no_thinking {
            2
        } else if cli.thinking_budget == Some(0) {
            1
        } else {
            0
        };
        Self {
            cli,
            tab: Tab::Overview,
            profile,
            agg_mode,
            thinking_mode,
            instances: Vec::new(),
            selected_idx: 0,
            views: HashMap::new(),
            running_url: None,
            active_cancel: None,
            baseline_report: baseline,
            modal_markdown: None,
            modal_scroll: 0,
            banner_note: "Discovering local superalloy / mDNS / lattice endpoints...".into(),
            should_quit: false,
        }
    }

    pub fn selected_instance(&self) -> Option<&DiscoveredInstance> {
        self.instances.get(self.selected_idx)
    }

    pub fn current_view(&self) -> Option<&InstanceViewState> {
        let inst = self.selected_instance()?;
        self.views.get(&inst.base_url)
    }

    pub fn thinking_label(&self) -> &'static str {
        match self.thinking_mode {
            0 => "auto64",
            1 => "uncap",
            _ => "no-think",
        }
    }
}

pub async fn run_tui(cli: Cli, baseline_path: Option<PathBuf>) -> Result<()> {
    let baseline = match baseline_path {
        Some(p) => Some(compare::load_report(&p)?),
        None => None,
    };

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = run_event_loop(&mut terminal, cli, baseline).await;

    let _ = disable_raw_mode();
    let _ = execute!(terminal.backend_mut(), LeaveAlternateScreen);
    let _ = terminal.show_cursor();
    res
}

async fn run_event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    cli: Cli,
    baseline: Option<ClinkReport>,
) -> Result<()> {
    let mut app = App::new(cli.clone(), baseline);
    let (tx, mut rx) = mpsc::unbounded_channel::<BgMessage>();

    spawn_discovery(&app.cli, tx.clone());
    let mut last_poll = Instant::now();

    while !app.should_quit {
        while let Ok(msg) = rx.try_recv() {
            handle_bg_message(&mut app, msg);
        }

        if last_poll.elapsed() >= Duration::from_secs(2) {
            last_poll = Instant::now();
            if let Some(inst) = app.selected_instance().cloned() {
                let api_key = app.cli.api_key.clone();
                let sa_bin = app.cli.superalloy_bin.clone();
                let tx_p = tx.clone();
                tokio::spawn(async move {
                    let metrics = ForgeClient::new(&inst.base_url, api_key)
                        .ok()
                        .map(|c| async move { c.fetch_metrics().await.ok() });
                    let m = match metrics {
                        Some(f) => f.await,
                        None => None,
                    };
                    let topo = if inst.topology.mode == "apple-silicon" {
                        let host = crate::discovery::read_hostname();
                        tokio::task::spawn_blocking(move || {
                            crate::discovery::apple_silicon::sample_local_apple_silicon(
                                &host,
                                sa_bin.as_deref(),
                            )
                            .ok()
                            .map(|gpus| ClusterTopology {
                                mode: "apple-silicon".into(),
                                hosts: vec![crate::models::HostTopology {
                                    host,
                                    address: Some("127.0.0.1".into()),
                                    source: "apple-silicon".into(),
                                    reachable: true,
                                    error: None,
                                    gpus,
                                }],
                                ..Default::default()
                            })
                        })
                        .await
                        .ok()
                        .flatten()
                    } else {
                        None
                    };
                    let _ = tx_p.send(BgMessage::LivePoll(inst.base_url, m, topo));
                });
            }
        }

        terminal.draw(|frame| ui::render(frame, &app))?;

        if event::poll(Duration::from_millis(60))?
            && let Event::Key(key) = event::read()?
            && key.kind == KeyEventKind::Press
        {
            handle_key(&mut app, key.code, key.modifiers, &tx);
        }
    }

    if let Some(cancel) = app.active_cancel.take() {
        cancel.cancel();
    }
    Ok(())
}

fn spawn_discovery(cli: &Cli, tx: mpsc::UnboundedSender<BgMessage>) {
    let opts = DiscoveryOptions {
        manual_urls: cli.url.clone(),
        api_key: cli.api_key.clone(),
        model_override: cli.model.clone(),
        superalloy_bin: cli.superalloy_bin.clone(),
        lattice_config: cli.lattice_config.clone(),
        config_dir: cli.config_dir.clone(),
        cluster: cli.cluster.clone(),
        group: cli.group.clone(),
        ssh_host: cli.ssh_host.clone(),
        ssh_user: cli.ssh_user.clone(),
        ssh_telemetry: !cli.no_ssh_telemetry,
        mdns_timeout_ms: 900,
    };
    tokio::spawn(async move {
        let list = discover_instances(&opts).await;
        let _ = tx.send(BgMessage::Discovered(list));
    });
}

fn handle_bg_message(app: &mut App, msg: BgMessage) {
    match msg {
        BgMessage::Discovered(list) => {
            let count = list.len();
            for inst in &list {
                app.views
                    .entry(inst.base_url.clone())
                    .or_insert_with(|| InstanceViewState::for_instance(inst));
            }
            app.instances = list;
            if app.selected_idx >= app.instances.len() {
                app.selected_idx = 0;
            }
            app.banner_note = if count == 0 {
                "No forge endpoints found. Start `superalloy run` or pass `--url`.".into()
            } else {
                format!("Discovered {count} forge endpoint(s).")
            };
        }
        BgMessage::LivePoll(url, m, topo) => {
            if let Some(v) = app.views.get_mut(&url) {
                if let Some(metrics) = m {
                    v.live_metrics = Some(metrics);
                }
                if let Some(t) = topo {
                    v.live_topology = Some(t);
                }
            }
        }
        BgMessage::Suite(url, ev) => {
            let v = app.views.entry(url.clone()).or_default();
            match ev {
                SuiteEvent::Status(s) => {
                    v.status_message = s.clone();
                    v.push_log(s);
                }
                SuiteEvent::Error(e) => {
                    v.push_log(format!("ERR: {e}"));
                }
                SuiteEvent::WarmupDone(ms) => {
                    v.push_log(format!("Warm-up complete ({ms:.1} ms)"));
                }
                SuiteEvent::LiveTick(snap) => {
                    v.live_tok_history.push(snap.live_tok_s.round() as u64);
                    if v.live_tok_history.len() > 80 {
                        v.live_tok_history.remove(0);
                    }
                    v.live_steps_history.push(snap.live_steps_s.round() as u64);
                    if v.live_steps_history.len() > 80 {
                        v.live_steps_history.remove(0);
                    }
                    v.live = Some(snap);
                }
                SuiteEvent::SmokeCheck(c) => v.smoke_checks.push(c),
                SuiteEvent::PrefillPoint(p) => v.prefill_points.push(p),
                SuiteEvent::PrefixCache(pc) => v.prefix_cache_check = Some(pc),
                SuiteEvent::DeepContextPoint(d) => v.deep_context_points.push(d),
                SuiteEvent::DecodeCell(c) => v.decode_cells.push(c),
                SuiteEvent::MixedFinished(m) => v.mixed_result = Some(m),
                SuiteEvent::EvalFinished(e) => v.eval_results.push(*e),
                SuiteEvent::ToolEvalFinished(t) => v.tool_eval_result = Some(*t),
                SuiteEvent::SpeedBenchFinished(sb) => v.speed_bench_result = Some(*sb),
                SuiteEvent::TopologySample(t) => v.live_topology = Some(t),
                SuiteEvent::Finished(report) => {
                    v.status_message = "Run completed.".into();
                    v.last_report = Some(*report);
                    v.run_started_at = None;
                    if app.running_url.as_deref() == Some(&url) {
                        app.running_url = None;
                        app.active_cancel = None;
                    }
                }
                SuiteEvent::TetrisFinished(_)
                | SuiteEvent::SpeedBenchQualitativeCell(_)
                | SuiteEvent::SpeedBenchThroughputCell(_) => {}
            }
        }
    }
}

fn handle_key(
    app: &mut App,
    code: KeyCode,
    modifiers: KeyModifiers,
    tx: &mpsc::UnboundedSender<BgMessage>,
) {
    if modifiers.contains(KeyModifiers::CONTROL) && code == KeyCode::Char('c') {
        app.should_quit = true;
        return;
    }

    if app.modal_markdown.is_some() {
        match code {
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('y') => {
                app.modal_markdown = None;
                app.modal_scroll = 0;
            }
            KeyCode::Down | KeyCode::Char('j') => {
                app.modal_scroll = app.modal_scroll.saturating_add(1);
            }
            KeyCode::Up | KeyCode::Char('k') => {
                app.modal_scroll = app.modal_scroll.saturating_sub(1);
            }
            _ => {}
        }
        return;
    }

    match code {
        KeyCode::Char('q') => app.should_quit = true,
        KeyCode::Tab | KeyCode::Right => app.tab = app.tab.next(),
        KeyCode::BackTab | KeyCode::Left => app.tab = app.tab.prev(),
        KeyCode::Char('1') => app.tab = Tab::Overview,
        KeyCode::Char('2') => app.tab = Tab::Smoke,
        KeyCode::Char('3') => app.tab = Tab::Prefill,
        KeyCode::Char('4') => app.tab = Tab::Decode,
        KeyCode::Char('5') => app.tab = Tab::Mixed,
        KeyCode::Char('6') => app.tab = Tab::Topology,
        KeyCode::Char('7') => app.tab = Tab::Compare,
        KeyCode::Char('8') => app.tab = Tab::Evals,
        KeyCode::Char('[') => {
            if !app.instances.is_empty() {
                app.selected_idx = (app.selected_idx + app.instances.len() - 1) % app.instances.len();
            }
        }
        KeyCode::Char(']') => {
            if !app.instances.is_empty() {
                app.selected_idx = (app.selected_idx + 1) % app.instances.len();
            }
        }
        KeyCode::Char('d') => {
            app.banner_note = "Rescanning superalloy / mDNS / lattice endpoints...".into();
            spawn_discovery(&app.cli, tx.clone());
        }
        KeyCode::Char('k') => {
            app.profile = match app.profile {
                Profile::Quick => Profile::C1,
                Profile::C1 => Profile::Standard,
                Profile::Standard => Profile::Full,
                Profile::Full => Profile::Quick,
            };
        }
        KeyCode::Char('a') => {
            app.agg_mode = app.agg_mode.toggle();
        }
        KeyCode::Char('t') => {
            app.thinking_mode = (app.thinking_mode + 1) % 3;
        }
        KeyCode::Char('c') => {
            if let Some(cancel) = app.active_cancel.take() {
                cancel.cancel();
                app.banner_note = "Cancelling active run...".into();
            }
        }
        KeyCode::Char('r') => launch_suites(app, vec![SuiteKind::All], tx),
        KeyCode::Char('s') => launch_suites(app, vec![SuiteKind::Smoke], tx),
        KeyCode::Char('p') => launch_suites(app, vec![SuiteKind::Prefill], tx),
        KeyCode::Char('e') => launch_suites(app, vec![SuiteKind::Decode], tx),
        KeyCode::Char('m') => launch_suites(app, vec![SuiteKind::Mixed], tx),
        KeyCode::Char('b') => launch_suites(app, vec![SuiteKind::SpeedBench], tx),
        KeyCode::Char('v') => launch_suites(app, vec![SuiteKind::Evals], tx),
        KeyCode::Char('w') => {
            if let Some(inst) = app.selected_instance().cloned()
                && let Some(v) = app.views.get_mut(&inst.base_url)
                && let Some(ref rep) = v.last_report
            {
                let fname = format!("clink-report-{}.json", Utc::now().format("%Y%m%d-%H%M%S"));
                if let Ok(json) = serde_json::to_string_pretty(rep)
                    && std::fs::write(&fname, json).is_ok()
                {
                    v.last_saved_path = Some(fname.clone());
                    app.banner_note = format!("Saved JSON report -> {fname}");
                }
            }
        }
        KeyCode::Char('y') => {
            if let Some(v) = app.current_view()
                && let Some(ref rep) = v.last_report
            {
                let mut rep_copy = rep.clone();
                rep_copy.provenance.config.agg_mode = app.agg_mode;
                let md = discord::format_from_report(&rep_copy);
                let note = match discord::copy_to_clipboard(&md) {
                    Ok(backend) => format!("Copied Markdown summary card via {backend}."),
                    Err(e) => format!("Markdown card ready (clipboard unavailable: {e})."),
                };
                app.banner_note = note;
                app.modal_markdown = Some(md);
                app.modal_scroll = 0;
            } else {
                app.banner_note = "Run a suite first before exporting a summary card.".into();
            }
        }
        _ => {}
    }
}

fn launch_suites(app: &mut App, suites: Vec<SuiteKind>, tx: &mpsc::UnboundedSender<BgMessage>) {
    if app.running_url.is_some() {
        app.banner_note = "A benchmark run is already active (press `c` to cancel).".into();
        return;
    }
    let Some(inst) = app.selected_instance().cloned() else {
        app.banner_note = "No endpoint selected.".into();
        return;
    };

    let mut cli_clone = app.cli.clone();
    cli_clone.profile = app.profile;
    cli_clone.agg_mode = app.agg_mode;
    match app.thinking_mode {
        0 => {
            cli_clone.no_thinking = false;
            cli_clone.thinking_budget = Some(64);
        }
        1 => {
            cli_clone.no_thinking = false;
            cli_clone.thinking_budget = Some(0);
        }
        _ => {
            cli_clone.no_thinking = true;
            cli_clone.thinking_budget = None;
        }
    }
    let cfg = RunConfig::from_cli(&cli_clone, suites);
    let cancel = CancellationToken::new();
    app.active_cancel = Some(cancel.clone());
    app.running_url = Some(inst.base_url.clone());

    if let Some(v) = app.views.get_mut(&inst.base_url) {
        v.run_started_at = Some(Instant::now());
        v.smoke_checks.clear();
        v.prefill_points.clear();
        v.decode_cells.clear();
        v.deep_context_points.clear();
        v.prefix_cache_check = None;
        v.status_message = "Starting suite run...".into();
    }

    let url = inst.base_url.clone();
    let api_key = app.cli.api_key.clone();
    let sa_bin = app.cli.superalloy_bin.clone();
    let lat_cfg = app.cli.lattice_config.clone();
    let cluster = app.cli.cluster.clone();
    let group = app.cli.group.clone();
    let tx_run = tx.clone();

    tokio::spawn(async move {
        let emit_url = url.clone();
        let emit_tx = tx_run.clone();
        let emit: Arc<dyn Fn(SuiteEvent) + Send + Sync> = Arc::new(move |ev| {
            let _ = emit_tx.send(BgMessage::Suite(emit_url.clone(), ev));
        });
        let _ = run_all_suites(
            &inst,
            api_key,
            &cfg,
            sa_bin.as_deref(),
            lat_cfg.as_deref(),
            cluster,
            group,
            cancel,
            emit,
        )
        .await;
    });
}
