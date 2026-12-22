use crate::source_test::ws;
use crate::views;

/// Commands that must keep plain output.
const PLAIN: &str = "mcp|--version|--recipe x mcp|tune --help|tune -h|tune --json|tune --verbose\
    |tune --profile-only|tune --script=a.js|tune --events-jsonl|tune --script a.js\
    |teleport --host a@h models|task transcribe a.wav --format json\
    |task transcribe a.wav --format=jsonl|task transcribe a.wav --jsonl";
const DRAWN: &str = "|tune|tune -- --verbose|teleport a@h|task transcribe a.wav|task ask hi";

#[test]
fn views_gates_non_views() {
    for (commands, want) in [(PLAIN, false), (DRAWN, true)] {
        for command in commands.split('|') {
            assert_eq!(views(&ws(command)), want, "{command}");
        }
    }
}
