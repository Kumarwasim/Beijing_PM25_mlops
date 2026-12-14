"""
Practical 15, Exercise B (extension) - Retry demonstration ONLY.

Purpose:
    Show what a Prefect retry looks like: this demo task deliberately
    fails on its first attempt and succeeds on the retry, so students can
    see attempts/states in the Prefect UI.

Guardrail (manual 15B):
    Retries are for TEMPORARY problems (brief network blip). They must
    NOT be added to data validation or model evaluation to hide real
    errors like a missing column - those should fail loudly instead.
    That is why the main orchestration flow keeps retries disabled.
"""

from prefect import flow, task

# Mutable counter simulating a transient failure: attempt 1 fails, 2 passes.
_attempts = {"count": 0}


@task(retries=1, retry_delay_seconds=1, log_prints=True)
def flaky_once():
    """Fail exactly once, then succeed - a safe place to observe retries."""
    _attempts["count"] += 1
    print(f"Attempt number: {_attempts['count']}")
    if _attempts["count"] == 1:
        raise RuntimeError("Simulated temporary failure (demo only).")
    return "Recovered on retry"


@flow(log_prints=True)
def retry_demo_flow():
    """Flow with a single retrying task; result proves recovery happened."""
    result = flaky_once()
    print("Final result:", result)
    return result


if __name__ == "__main__":
    retry_demo_flow()
