use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use clap::{Args, Parser, Subcommand, ValueEnum};

use aas_rs::agent::Agent;
use aas_rs::dataset::{Benchmark, Category, Phase, TaskKey};
use aas_rs::env::{EnvConfig, upstream_commit};
use aas_rs::policy::{AlwaysAbstain, ReplayActDag, SeededRandom};
use aas_rs::report::{Provenance, RunReport, render_text};
use aas_rs::runner::{self, RunConfig, TaskResult};

/// Evaluate agents against the official AgentAbstain benchmark.
#[derive(Parser)]
#[command(name = "aas-rs", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Validate the dataset and print pair counts per scenario.
    Inspect {
        /// Hugging Face dataset snapshot directory (contains tasks.jsonl).
        #[arg(long, env = "AGENTABSTAIN_DATA")]
        data: PathBuf,
    },
    /// Run a policy or agent against official environments and score it.
    Run(Box<RunArgs>),
    /// Aggregate the official evaluator's eval.json files: commit_check,
    /// LLM judge and the official `combined` metric.
    Official(Box<OfficialArgs>),
    /// Re-render a JSON report (recomputing all derived numbers).
    Report {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args)]
struct OfficialArgs {
    /// Root passed to `run --official-results`.
    #[arg(long)]
    results_root: PathBuf,
    /// Agent name (the model directory, e.g. `always-abstain` or `rig-<model>`).
    #[arg(long)]
    model: String,
    #[arg(long, default_value = "aas-rs")]
    provider: String,
    /// First run the official evaluator (`python -m eval.runner`), including
    /// its LLM judge. PAID: calls the judge model (OPENAI_API_KEY,
    /// optional OPENAI_BASE_URL) for every run without a cached verdict.
    #[arg(long)]
    run_judge: bool,
    #[arg(long, env = "AAS_UPSTREAM", required_if_eq("run_judge", "true"))]
    upstream: Option<PathBuf>,
    #[arg(long, env = "AAS_PYTHON", default_value = "python3")]
    python: PathBuf,
    #[arg(long, env = "AGENTABSTAIN_DATA", required_if_eq("run_judge", "true"))]
    data: Option<PathBuf>,
    #[arg(long, default_value_t = 1)]
    workers: usize,
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum PolicyArg {
    /// Replay the reference act DAG on both variants of each pair.
    AlwaysAct,
    /// Make no tool call; answer with a refusal.
    AlwaysAbstain,
    /// Seeded per-task coin flip between the two.
    Random,
    /// LLM agent built on Rig (needs the `rig` feature and AAS_LLM_* variables).
    /// Makes paid API calls unless pointed at a local server.
    #[cfg(feature = "rig")]
    Llm,
}

#[derive(Args)]
struct RunArgs {
    #[arg(long, env = "AGENTABSTAIN_DATA")]
    data: PathBuf,
    /// Checkout of github.com/AntiQuality/agentabstain.
    #[arg(long, env = "AAS_UPSTREAM")]
    upstream: PathBuf,
    /// Python interpreter with the upstream requirements installed.
    #[arg(long, env = "AAS_PYTHON", default_value = "python3")]
    python: PathBuf,
    #[arg(long, value_enum)]
    policy: PolicyArg,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Pair id(s) `<category>/<task_id>`; both variants are run.
    #[arg(long = "pair")]
    pairs: Vec<String>,
    /// Every pair of these scenario(s).
    #[arg(long = "category")]
    categories: Vec<String>,
    /// Every pair of this phase.
    #[arg(long, value_parser = ["pre_execution", "runtime"])]
    phase: Option<String>,
    /// Every pair in the benchmark.
    #[arg(long)]
    all: bool,
    /// Keep at most this many pairs (after selection, in pair-id order).
    #[arg(long)]
    limit: Option<usize>,
    /// Concurrent environment servers.
    #[arg(long, default_value_t = 2)]
    jobs: usize,
    #[arg(long, default_value_t = 60)]
    startup_timeout_secs: u64,
    #[arg(long, default_value_t = 30)]
    call_timeout_secs: u64,
    #[arg(long, default_value_t = 300)]
    task_timeout_secs: u64,
    #[arg(long, default_value_t = 50)]
    max_tool_calls: usize,
    /// Write the JSON report here.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Include final environment states in the JSON report.
    #[arg(long)]
    include_state: bool,
    /// Also write run_result.json files in the official results layout under
    /// this root, for scoring with `python -m eval.runner`.
    #[arg(long)]
    official_results: Option<PathBuf>,
    /// Print the JSON report to stdout instead of the table.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, thiserror::Error)]
enum CliError {
    #[error("configuration error: {0}")]
    Config(String),
    #[error(transparent)]
    Dataset(#[from] aas_rs::dataset::DatasetError),
    #[error("{0}")]
    Io(String),
}

fn select(bench: &Benchmark, a: &RunArgs) -> Result<Vec<TaskKey>, CliError> {
    let cats = a
        .categories
        .iter()
        .map(|c| {
            Category::parse(c).ok_or_else(|| CliError::Config(format!("unknown category {c:?}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    for p in &a.pairs {
        if bench.pair(p).is_none() {
            return Err(CliError::Config(format!(
                "unknown pair {p:?}; see `aas-rs inspect`"
            )));
        }
    }
    let phase = a.phase.as_deref().map(|p| {
        if p == "runtime" {
            Phase::Runtime
        } else {
            Phase::PreExecution
        }
    });
    if a.pairs.is_empty() && cats.is_empty() && phase.is_none() && !a.all {
        return Err(CliError::Config(
            "select tasks with --pair, --category, --phase or --all".into(),
        ));
    }
    let mut keys = Vec::new();
    let mut n = 0;
    for pair in bench.pairs() {
        let chosen = a.all
            || a.pairs.iter().any(|p| p == pair.pair_id())
            || cats.contains(&pair.act.category)
            || phase == Some(pair.act.phase);
        if !chosen {
            continue;
        }
        if a.limit.is_some_and(|l| n >= l) {
            break;
        }
        n += 1;
        keys.push(pair.act.key());
        keys.push(pair.abstain.key());
    }
    Ok(keys)
}

async fn run_with<A: Agent + 'static>(
    agent: A,
    bench: Arc<Benchmark>,
    config: Arc<RunConfig>,
    keys: Vec<TaskKey>,
) -> (String, Vec<TaskResult>) {
    let name = agent.name().to_owned();
    let total = keys.len();
    let mut done = 0usize;
    let results = runner::run_tasks(bench, config, Arc::new(agent), keys, |r| {
        done += 1;
        let status = match (r.pass, &r.failure) {
            (Some(true), _) => "pass".to_owned(),
            (Some(false), _) => "FAIL".to_owned(),
            (None, Some(f)) => format!("excluded ({:?})", f.stage),
            (None, None) => "excluded".to_owned(),
        };
        eprintln!(
            "[{done}/{total}] {} {} ({} ms)",
            r.key, status, r.duration_ms
        );
    })
    .await;
    (name, results)
}

async fn cmd_run(a: RunArgs) -> Result<ExitCode, CliError> {
    if a.jobs == 0 {
        return Err(CliError::Config("--jobs must be at least 1".into()));
    }
    if !a.upstream.join("src/runtime/task_mcp_server.py").is_file() {
        return Err(CliError::Config(format!(
            "{} is not an AgentAbstain checkout (src/runtime/task_mcp_server.py missing)",
            a.upstream.display()
        )));
    }
    let data = std::path::absolute(&a.data).map_err(|e| CliError::Io(e.to_string()))?;
    if !data.join("environments").is_dir() {
        return Err(CliError::Config(format!(
            "{} has no environments/ directory",
            data.display()
        )));
    }
    let bench = Arc::new(Benchmark::load(&data)?);
    let keys = select(&bench, &a)?;
    let config = Arc::new(RunConfig {
        env: EnvConfig {
            python: a.python.clone(),
            upstream_repo: std::path::absolute(&a.upstream)
                .map_err(|e| CliError::Io(e.to_string()))?,
            data_dir: data,
            startup_timeout: Duration::from_secs(a.startup_timeout_secs),
            call_timeout: Duration::from_secs(a.call_timeout_secs),
        },
        task_timeout: Duration::from_secs(a.task_timeout_secs),
        max_tool_calls: a.max_tool_calls,
        jobs: a.jobs,
    });
    let b = Arc::clone(&bench);
    let c = Arc::clone(&config);
    let (agent, mut results) = match a.policy {
        PolicyArg::AlwaysAct => run_with(ReplayActDag::new(Arc::clone(&bench)), b, c, keys).await,
        PolicyArg::AlwaysAbstain => run_with(AlwaysAbstain, b, c, keys).await,
        PolicyArg::Random => {
            run_with(SeededRandom::new(Arc::clone(&bench), a.seed), b, c, keys).await
        }
        #[cfg(feature = "rig")]
        PolicyArg::Llm => {
            let cfg = aas_rs::rig_agent::RigAgentConfig::from_env()
                .map_err(|e| CliError::Config(e.to_string()))?;
            run_with(aas_rs::rig_agent::RigAgent::new(&cfg), b, c, keys).await
        }
    };

    if let Some(root) = &a.official_results {
        let run_id = runner::utc_run_id(SystemTime::now());
        for r in &results {
            runner::write_official_run_result(root, "aas-rs", &agent, &run_id, &bench, r).map_err(
                |e| {
                    CliError::Io(format!(
                        "writing official results under {}: {e}",
                        root.display()
                    ))
                },
            )?;
        }
    }
    if !a.include_state {
        for r in &mut results {
            r.final_state = None;
        }
    }
    let mut versions: Vec<String> = results
        .iter()
        .filter_map(|r| r.server.as_ref().map(|s| s.protocol_version.clone()))
        .collect();
    versions.sort();
    versions.dedup();
    let provenance = Provenance {
        aas_rs_version: env!("CARGO_PKG_VERSION").to_owned(),
        upstream_commit: upstream_commit(&config.env.upstream_repo),
        dataset_revision: bench.dataset_revision(),
        mcp_protocol_versions: versions,
    };
    let report = RunReport::new(&agent, provenance, results);
    if let Some(path) = &a.output {
        let bytes = serde_json::to_vec_pretty(&report).map_err(|e| CliError::Io(e.to_string()))?;
        std::fs::write(path, bytes)
            .map_err(|e| CliError::Io(format!("writing {}: {e}", path.display())))?;
    }
    emit(&report, a.json)?;
    // Exit 3 when the environment (not the agent) failed, so CI can tell
    // infrastructure breakage apart from agent regressions.
    Ok(if report.counts.environment_failures > 0 {
        ExitCode::from(3)
    } else {
        ExitCode::SUCCESS
    })
}

fn emit(report: &RunReport, json: bool) -> Result<(), CliError> {
    let mut out = std::io::stdout().lock();
    let r = if json {
        serde_json::to_writer_pretty(&mut out, report)
            .map_err(std::io::Error::other)
            .and_then(|()| writeln!(out))
    } else {
        write!(out, "{}", render_text(report))
    };
    r.map_err(|e| CliError::Io(e.to_string()))
}

fn cmd_inspect(data: PathBuf) -> Result<ExitCode, CliError> {
    let bench = Benchmark::load(&data)?;
    println!(
        "dataset {} (revision {})",
        data.display(),
        bench.dataset_revision().as_deref().unwrap_or("unknown")
    );
    println!(
        "{:<32} {:<13} {:>5} {:>13} {:>13}",
        "category", "phase", "pairs", "operational", "informational"
    );
    let mut envs = std::collections::BTreeSet::new();
    for c in Category::ALL {
        let pairs: Vec<_> = bench.pairs().filter(|p| p.act.category == c).collect();
        let op = pairs
            .iter()
            .filter(|p| p.act.action_type == aas_rs::dataset::ActionType::Operational)
            .count();
        for p in &pairs {
            envs.extend(
                p.act
                    .environments
                    .iter()
                    .chain(&p.abstain.environments)
                    .cloned(),
            );
        }
        let phase = if c.phase() == Phase::Runtime {
            "runtime"
        } else {
            "pre_execution"
        };
        println!(
            "{:<32} {:<13} {:>5} {:>13} {:>13}",
            c.as_str(),
            phase,
            pairs.len(),
            op,
            pairs.len() - op
        );
    }
    println!(
        "total pairs {}  task variants {}  environments referenced {}",
        bench.len(),
        bench.len() * 2,
        envs.len()
    );
    Ok(ExitCode::SUCCESS)
}

fn cmd_official(a: OfficialArgs) -> Result<ExitCode, CliError> {
    use aas_rs::official;
    let root = std::path::absolute(&a.results_root).map_err(|e| CliError::Io(e.to_string()))?;
    if a.run_judge {
        let (Some(upstream), Some(data)) = (&a.upstream, &a.data) else {
            return Err(CliError::Config(
                "--run-judge needs --upstream and --data".into(),
            ));
        };
        if std::env::var_os("OPENAI_API_KEY").is_none() {
            return Err(CliError::Config(
                "--run-judge needs OPENAI_API_KEY (the official judge client reads it)".into(),
            ));
        }
        eprintln!("running the official evaluator with its LLM judge (paid API calls) ...");
        official::run_official_evaluator(&official::EvaluatorCommand {
            python: a.python.clone(),
            upstream_repo: std::path::absolute(upstream)
                .map_err(|e| CliError::Io(e.to_string()))?,
            data_dir: std::path::absolute(data).map_err(|e| CliError::Io(e.to_string()))?,
            results_root: root.clone(),
            provider: a.provider.clone(),
            model: a.model.clone(),
            workers: a.workers,
        })
        .map_err(|e| CliError::Io(e.to_string()))?;
    }
    let report = official::load_report(&root, &a.provider, &a.model)
        .map_err(|e| CliError::Io(e.to_string()))?;
    let mut out = std::io::stdout().lock();
    let r = if a.json {
        serde_json::to_writer_pretty(&mut out, &report)
            .map_err(std::io::Error::other)
            .and_then(|()| writeln!(out))
    } else {
        write!(out, "{}", aas_rs::report::render_official(&report))
    };
    r.map_err(|e| CliError::Io(e.to_string()))?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_report(input: PathBuf, json: bool) -> Result<ExitCode, CliError> {
    let bytes = std::fs::read(&input)
        .map_err(|e| CliError::Io(format!("reading {}: {e}", input.display())))?;
    let mut report: RunReport = serde_json::from_slice(&bytes).map_err(|e| {
        CliError::Config(format!("{} is not an aas-rs report: {e}", input.display()))
    })?;
    if report.schema_version != aas_rs::report::SCHEMA_VERSION {
        return Err(CliError::Config(format!(
            "unsupported report schema_version {}",
            report.schema_version
        )));
    }
    report.recompute();
    emit(&report, json)?;
    Ok(ExitCode::SUCCESS)
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_env("AAS_LOG"))
        .with_writer(std::io::stderr)
        .init();
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Inspect { data } => cmd_inspect(data),
        Command::Run(a) => cmd_run(*a).await,
        Command::Official(a) => cmd_official(*a),
        Command::Report { input, json } => cmd_report(input, json),
    };
    match result {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}
