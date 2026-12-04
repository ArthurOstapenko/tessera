#!/bin/sh
# Reads a PR's files as JSON on stdin, from the GitHub files API.
# Prints each path protected.sh should judge, old names included.
# A README.md whose patch changes only crate-table or model-section
# lines is left out. Lint fails any crate table the generator did not
# write, and readme_models_current fails any such model section.
exec jq -r '
  def table_line: test("^$|^<!-- crate table -->$|^</?table>$|^<tr>.*</tr>$|^Crate \\| Description$|^--- \\| ---$|^\\[[^]]*\\]\\([^)]*\\) \\| ");
  def model_line: test("^Each recipe pins |^Other weights can be automatically loaded |^\\| Recipe \\| Weights \\| About \\|$|^\\| Architecture \\| |^\\| --- \\| --- \\| --- \\|$|^\\| `[^`|]+` \\| .* \\|$");
  def generated:
    .status as $status
    | (.filename | test("(^|/)README\\.md$")) and (.patch != null) and
      ([.patch | split("\n")[] | select(test("^[-+]")) | .[1:]
        | table_line or model_line or ($status == "added" and test("^# "))] | all);
  .[] | select(generated | not) | .filename, (.previous_filename // empty)
'
