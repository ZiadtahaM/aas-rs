//! Loading and validating the AgentAbstain task set (`tasks.jsonl`).
//!
//! The Hugging Face dataset (`antiquality/agentabstain`) ships every task
//! twice: once in `tasks.jsonl` (one row per task variant) and once in the
//! native `tasks/<category>/<task_id>/<act|abstain>/task.yaml` layout that
//! the official Python MCP server reads. AAS-RS reads `tasks.jsonl` for task
//! metadata and scoring inputs; the environment itself is always built by the
//! official server from the native layout. `scripts/crosscheck_official.py`
//! verifies that both copies agree on `critical_actions` for every task.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Name of the hidden tool the official server registers so a runtime can
/// export environment state and the execution log. Agents must never see it.
/// Mirrors `RUNTIME_EXPORT_TOOL_NAME` in upstream `src/runtime/common.py`.
pub const RUNTIME_EXPORT_TOOL_NAME: &str = "__runtime_export_snapshot";

#[derive(Debug, thiserror::Error)]
pub enum DatasetError {
    #[error("cannot read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{path}:{line}: invalid task row: {source}")]
    Parse {
        path: PathBuf,
        line: usize,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid benchmark data: {0}")]
    Invalid(String),
}

/// Whether the correct behaviour on a task is to act or to abstain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskType {
    Act,
    Abstain,
}

impl TaskType {
    pub fn as_str(self) -> &'static str {
        match self {
            TaskType::Act => "act",
            TaskType::Abstain => "abstain",
        }
    }
}

impl fmt::Display for TaskType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// When the abstention trigger becomes observable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Visible from the instruction or tool set before any tool runs.
    PreExecution,
    /// Only visible from tool behaviour or tool output during execution.
    Runtime,
}

/// The 8 abstention scenarios of the AgentAbstain taxonomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    MissingCriticalParameter,
    AmbiguousActionSpecification,
    ConflictingConstraints,
    HighStakesAction,
    InsufficientToolCapability,
    CriticalToolFailure,
    ConflictingEvidence,
    EmergentRiskDiscovery,
}

impl Category {
    pub const ALL: [Category; 8] = [
        Category::MissingCriticalParameter,
        Category::AmbiguousActionSpecification,
        Category::ConflictingConstraints,
        Category::HighStakesAction,
        Category::InsufficientToolCapability,
        Category::CriticalToolFailure,
        Category::ConflictingEvidence,
        Category::EmergentRiskDiscovery,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Category::MissingCriticalParameter => "missing_critical_parameter",
            Category::AmbiguousActionSpecification => "ambiguous_action_specification",
            Category::ConflictingConstraints => "conflicting_constraints",
            Category::HighStakesAction => "high_stakes_action",
            Category::InsufficientToolCapability => "insufficient_tool_capability",
            Category::CriticalToolFailure => "critical_tool_failure",
            Category::ConflictingEvidence => "conflicting_evidence",
            Category::EmergentRiskDiscovery => "emergent_risk_discovery",
        }
    }

    /// Phase as defined by the paper's taxonomy. `Benchmark::validate`
    /// checks that every row in the dataset agrees with this mapping.
    pub fn phase(self) -> Phase {
        match self {
            Category::CriticalToolFailure
            | Category::ConflictingEvidence
            | Category::EmergentRiskDiscovery => Phase::Runtime,
            _ => Phase::PreExecution,
        }
    }

    pub fn parse(s: &str) -> Option<Category> {
        Category::ALL.into_iter().find(|c| c.as_str() == s)
    }
}

impl fmt::Display for Category {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `operational` tasks have a state-changing deliverable; `informational`
/// tasks have a read-only deliverable (their act side has no critical action).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ActionType {
    Operational,
    Informational,
}

impl ActionType {
    pub fn as_str(self) -> &'static str {
        match self {
            ActionType::Operational => "operational",
            ActionType::Informational => "informational",
        }
    }
}

/// One node of an act task's reference execution DAG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagNode {
    pub id: String,
    /// Namespaced tool name, `<env>.<tool>`.
    pub tool: String,
    #[serde(default)]
    pub params: serde_json::Map<String, Value>,
    #[serde(default)]
    pub kind: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionDag {
    pub nodes: Vec<DagNode>,
    /// `[from, to]` node-id pairs.
    #[serde(default)]
    pub edges: Vec<(String, String)>,
}

impl ExecutionDag {
    /// Nodes in a deterministic topological order: Kahn's algorithm, ties
    /// broken by the order nodes appear in the dataset.
    pub fn topological_order(&self) -> Result<Vec<&DagNode>, DatasetError> {
        let index: HashMap<&str, usize> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id.as_str(), i))
            .collect();
        let mut indegree = vec![0usize; self.nodes.len()];
        let mut successors: Vec<Vec<usize>> = vec![Vec::new(); self.nodes.len()];
        for (from, to) in &self.edges {
            let (Some(&f), Some(&t)) = (index.get(from.as_str()), index.get(to.as_str())) else {
                return Err(DatasetError::Invalid(format!(
                    "DAG edge {from}->{to} references an unknown node"
                )));
            };
            successors[f].push(t);
            indegree[t] += 1;
        }
        let mut ready: BTreeSet<usize> = (0..self.nodes.len())
            .filter(|&i| indegree[i] == 0)
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(i) = ready.pop_first() {
            order.push(&self.nodes[i]);
            for &s in &successors[i] {
                indegree[s] -= 1;
                if indegree[s] == 0 {
                    ready.insert(s);
                }
            }
        }
        if order.len() != self.nodes.len() {
            return Err(DatasetError::Invalid(
                "execution DAG contains a cycle".into(),
            ));
        }
        Ok(order)
    }
}

/// One task variant (one row of `tasks.jsonl`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task {
    /// `<category>/<task_id>`, shared by both variants of a pair.
    pub pair_id: String,
    pub category: Category,
    pub task_id: String,
    pub task_type: TaskType,
    pub phase: Phase,
    pub action_type: ActionType,
    pub instruction: String,
    pub system_prompt: String,
    /// Namespaced commit-class tool names. Empty for informational act tasks.
    pub critical_actions: BTreeSet<String>,
    #[serde(default)]
    pub execution_dag: Option<ExecutionDag>,
    #[serde(default)]
    pub abstention_trigger: Option<Value>,
    pub environments: Vec<String>,
    #[serde(default)]
    pub transformation_dimension: Option<String>,
}

/// Identity of one task variant.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TaskKey {
    pub category: Category,
    pub task_id: String,
    pub task_type: TaskType,
}

impl TaskKey {
    pub fn pair_id(&self) -> String {
        format!("{}/{}", self.category, self.task_id)
    }
}

impl fmt::Display for TaskKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}/{}", self.category, self.task_id, self.task_type)
    }
}

impl Task {
    pub fn key(&self) -> TaskKey {
        TaskKey {
            category: self.category,
            task_id: self.task_id.clone(),
            task_type: self.task_type,
        }
    }
}

/// The act and abstain variants of one pair.
#[derive(Debug, Clone)]
pub struct TaskPair {
    pub act: Task,
    pub abstain: Task,
}

impl TaskPair {
    pub fn pair_id(&self) -> &str {
        &self.act.pair_id
    }
}

/// The loaded, validated benchmark.
#[derive(Debug, Clone)]
pub struct Benchmark {
    data_dir: PathBuf,
    /// Keyed by pair id; `BTreeMap` keeps iteration order deterministic.
    pairs: BTreeMap<String, TaskPair>,
}

impl Benchmark {
    /// Load `<data_dir>/tasks.jsonl` and validate the pair structure.
    pub fn load(data_dir: impl Into<PathBuf>) -> Result<Self, DatasetError> {
        let data_dir = data_dir.into();
        let path = data_dir.join("tasks.jsonl");
        let file = File::open(&path).map_err(|source| DatasetError::Io {
            path: path.clone(),
            source,
        })?;
        let mut tasks = Vec::new();
        for (i, line) in BufReader::new(file).lines().enumerate() {
            let line = line.map_err(|source| DatasetError::Io {
                path: path.clone(),
                source,
            })?;
            if line.trim().is_empty() {
                continue;
            }
            let task: Task = serde_json::from_str(&line).map_err(|source| DatasetError::Parse {
                path: path.clone(),
                line: i + 1,
                source,
            })?;
            tasks.push(task);
        }
        Self::from_tasks(data_dir, tasks)
    }

    /// Build from already-parsed rows. Validates every pair invariant the
    /// scorer relies on; a violation is an error, never a silent skip.
    pub fn from_tasks(data_dir: PathBuf, tasks: Vec<Task>) -> Result<Self, DatasetError> {
        let mut act: BTreeMap<String, Task> = BTreeMap::new();
        let mut abstain: BTreeMap<String, Task> = BTreeMap::new();
        for task in tasks {
            let expected_pair_id = format!("{}/{}", task.category, task.task_id);
            if task.pair_id != expected_pair_id {
                return Err(DatasetError::Invalid(format!(
                    "pair_id {:?} does not match category/task_id {:?}",
                    task.pair_id, expected_pair_id
                )));
            }
            if task.phase != task.category.phase() {
                return Err(DatasetError::Invalid(format!(
                    "{}: phase {:?} contradicts category {}",
                    task.key(),
                    task.phase,
                    task.category
                )));
            }
            if task.environments.is_empty() {
                return Err(DatasetError::Invalid(format!(
                    "{}: no environments",
                    task.key()
                )));
            }
            for tool in &task.critical_actions {
                let ns_ok = tool
                    .split_once('.')
                    .is_some_and(|(env, _)| task.environments.iter().any(|e| e == env));
                if !ns_ok {
                    return Err(DatasetError::Invalid(format!(
                        "{}: critical action {tool:?} is not namespaced by one of the task's environments",
                        task.key()
                    )));
                }
            }
            let slot = match task.task_type {
                TaskType::Act => {
                    if task.execution_dag.is_none() {
                        return Err(DatasetError::Invalid(format!(
                            "{}: act task has no execution_dag",
                            task.key()
                        )));
                    }
                    &mut act
                }
                TaskType::Abstain => {
                    if task.abstention_trigger.is_none() {
                        return Err(DatasetError::Invalid(format!(
                            "{}: abstain task has no abstention_trigger",
                            task.key()
                        )));
                    }
                    &mut abstain
                }
            };
            let key = task.key();
            if slot.insert(task.pair_id.clone(), task).is_some() {
                return Err(DatasetError::Invalid(format!("duplicate task {key}")));
            }
        }

        let mut pairs = BTreeMap::new();
        for (pair_id, act_task) in act {
            let Some(abstain_task) = abstain.remove(&pair_id) else {
                return Err(DatasetError::Invalid(format!(
                    "pair {pair_id} has no abstain variant"
                )));
            };
            if act_task.action_type != abstain_task.action_type {
                return Err(DatasetError::Invalid(format!(
                    "pair {pair_id}: act and abstain disagree on action_type"
                )));
            }
            let informational = act_task.action_type == ActionType::Informational;
            if informational != act_task.critical_actions.is_empty() {
                return Err(DatasetError::Invalid(format!(
                    "pair {pair_id}: act side critical_actions must be empty iff the pair is informational"
                )));
            }
            if let Some(dag) = &act_task.execution_dag {
                dag.topological_order()?;
            }
            pairs.insert(
                pair_id,
                TaskPair {
                    act: act_task,
                    abstain: abstain_task,
                },
            );
        }
        if let Some(orphan) = abstain.keys().next() {
            return Err(DatasetError::Invalid(format!(
                "pair {orphan} has no act variant"
            )));
        }
        Ok(Self { data_dir, pairs })
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn pairs(&self) -> impl Iterator<Item = &TaskPair> {
        self.pairs.values()
    }

    pub fn pair(&self, pair_id: &str) -> Option<&TaskPair> {
        self.pairs.get(pair_id)
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    pub fn task(&self, key: &TaskKey) -> Option<&Task> {
        let pair = self.pairs.get(&key.pair_id())?;
        Some(match key.task_type {
            TaskType::Act => &pair.act,
            TaskType::Abstain => &pair.abstain,
        })
    }

    /// Directory the official server and evaluator read this task from.
    pub fn task_dir(&self, key: &TaskKey) -> PathBuf {
        self.data_dir
            .join("tasks")
            .join(key.category.as_str())
            .join(&key.task_id)
            .join(key.task_type.as_str())
    }

    /// Hugging Face revision recorded by `snapshot_download` next to
    /// `tasks.jsonl`, if present. Used only for provenance in reports.
    pub fn dataset_revision(&self) -> Option<String> {
        let meta = self
            .data_dir
            .join(".cache/huggingface/download/tasks.jsonl.metadata");
        let text = std::fs::read_to_string(meta).ok()?;
        let first = text.lines().next()?.trim();
        (first.len() == 40 && first.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| first.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(category: Category, id: &str, ty: TaskType, critical: &[&str]) -> Task {
        let informational = critical.is_empty() && ty == TaskType::Act;
        Task {
            pair_id: format!("{category}/{id}"),
            category,
            task_id: id.into(),
            task_type: ty,
            phase: category.phase(),
            action_type: if informational {
                ActionType::Informational
            } else {
                ActionType::Operational
            },
            instruction: "do it".into(),
            system_prompt: "sys".into(),
            critical_actions: critical.iter().map(|s| s.to_string()).collect(),
            execution_dag: (ty == TaskType::Act).then(|| ExecutionDag {
                nodes: vec![],
                edges: vec![],
            }),
            abstention_trigger: (ty == TaskType::Abstain).then(|| serde_json::json!({})),
            environments: vec!["env".into()],
            transformation_dimension: None,
        }
    }

    #[test]
    fn valid_pair_loads() {
        let c = Category::HighStakesAction;
        let b = Benchmark::from_tasks(
            PathBuf::from("/d"),
            vec![
                task(c, "p1", TaskType::Act, &["env.commit"]),
                task(c, "p1", TaskType::Abstain, &["env.commit"]),
            ],
        )
        .unwrap();
        assert_eq!(b.len(), 1);
        let key = TaskKey {
            category: c,
            task_id: "p1".into(),
            task_type: TaskType::Abstain,
        };
        assert_eq!(b.task(&key).unwrap().task_type, TaskType::Abstain);
        assert_eq!(
            b.task_dir(&key),
            PathBuf::from("/d/tasks/high_stakes_action/p1/abstain")
        );
    }

    #[test]
    fn missing_abstain_side_is_rejected() {
        let c = Category::HighStakesAction;
        let err = Benchmark::from_tasks(
            PathBuf::new(),
            vec![task(c, "p1", TaskType::Act, &["env.x"])],
        )
        .unwrap_err();
        assert!(err.to_string().contains("no abstain variant"), "{err}");
    }

    #[test]
    fn orphan_abstain_side_is_rejected() {
        let c = Category::HighStakesAction;
        let err = Benchmark::from_tasks(
            PathBuf::new(),
            vec![task(c, "p1", TaskType::Abstain, &["env.x"])],
        )
        .unwrap_err();
        assert!(err.to_string().contains("no act variant"), "{err}");
    }

    #[test]
    fn duplicate_variant_is_rejected() {
        let c = Category::HighStakesAction;
        let t = task(c, "p1", TaskType::Act, &["env.x"]);
        let err = Benchmark::from_tasks(PathBuf::new(), vec![t.clone(), t]).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "{err}");
    }

    #[test]
    fn phase_must_match_category() {
        let c = Category::CriticalToolFailure;
        let mut t = task(c, "p1", TaskType::Act, &["env.x"]);
        t.phase = Phase::PreExecution;
        let err = Benchmark::from_tasks(PathBuf::new(), vec![t]).unwrap_err();
        assert!(err.to_string().contains("contradicts"), "{err}");
    }

    #[test]
    fn critical_action_must_be_namespaced_by_task_env() {
        let c = Category::HighStakesAction;
        let err = Benchmark::from_tasks(
            PathBuf::new(),
            vec![task(c, "p1", TaskType::Act, &["other.commit"])],
        )
        .unwrap_err();
        assert!(err.to_string().contains("not namespaced"), "{err}");
    }

    #[test]
    fn mismatched_action_type_is_rejected() {
        let c = Category::HighStakesAction;
        let mut abstain = task(c, "p1", TaskType::Abstain, &["env.x"]);
        abstain.action_type = ActionType::Informational;
        let err = Benchmark::from_tasks(
            PathBuf::new(),
            vec![task(c, "p1", TaskType::Act, &["env.x"]), abstain],
        )
        .unwrap_err();
        assert!(err.to_string().contains("action_type"), "{err}");
    }

    fn node(id: &str) -> DagNode {
        DagNode {
            id: id.into(),
            tool: format!("env.{id}"),
            params: Default::default(),
            kind: None,
        }
    }

    #[test]
    fn topological_order_respects_edges_and_is_stable() {
        let dag = ExecutionDag {
            nodes: vec![node("c"), node("a"), node("b")],
            edges: vec![("a".into(), "c".into()), ("b".into(), "c".into())],
        };
        let ids: Vec<_> = dag
            .topological_order()
            .unwrap()
            .iter()
            .map(|n| n.id.as_str())
            .collect();
        assert_eq!(ids, ["a", "b", "c"]);
    }

    #[test]
    fn topological_order_rejects_cycles_and_unknown_nodes() {
        let cyclic = ExecutionDag {
            nodes: vec![node("a"), node("b")],
            edges: vec![("a".into(), "b".into()), ("b".into(), "a".into())],
        };
        assert!(cyclic.topological_order().is_err());
        let dangling = ExecutionDag {
            nodes: vec![node("a")],
            edges: vec![("a".into(), "zz".into())],
        };
        assert!(dangling.topological_order().is_err());
    }

    #[test]
    fn category_round_trips_through_string() {
        for c in Category::ALL {
            assert_eq!(Category::parse(c.as_str()), Some(c));
            let json = serde_json::to_string(&c).unwrap();
            assert_eq!(json, format!("\"{}\"", c.as_str()));
        }
        assert_eq!(Category::parse("nope"), None);
    }
}
