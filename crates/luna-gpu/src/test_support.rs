//! Shared test helpers for `luna-gpu` unit tests.

/// Runs a single test function in a fresh subprocess of the current test binary
/// with `extra_args` and `envs`, returning `Ok(())` iff the subprocess exits
/// cleanly and reports `"1 passed;"` (catching mismatched test filter names).
pub(crate) fn run_child_test(
    test_name: &str,
    extra_args: &[&str],
    envs: &[(&str, &str)],
) -> Result<(), String> {
    let mut command =
        std::process::Command::new(std::env::current_exe().expect("this test binary"));
    command
        .args(["--exact", test_name, "--test-threads=1"])
        .args(extra_args);
    for &(k, v) in envs {
        command.env(k, v);
    }
    let out = command.output().expect("the test binary started again");
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    // One test run: a name that matches none passes with 0.
    if out.status.success() && said.contains("1 passed;") {
        Ok(())
    } else {
        Err(said)
    }
}
