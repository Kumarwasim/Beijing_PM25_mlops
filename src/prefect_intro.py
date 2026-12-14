"""
Practical 15 - Prefect syntax warm-up (manual section 7).

Purpose:
    Learn the only two decorators needed for the final flow:
      @task - a unit of work whose state/log Prefect records.
      @flow - the overall workflow that calls tasks in order.
    The second task DEPENDS on the first task's return value, so Prefect
    runs them in order and would not run task 2 if task 1 failed.
"""

from prefect import flow, task


@task
def prepare_message():
    """First task: produce the value the next task depends on."""
    print("Preparing the PM2.5 project.")
    return "Project is ready"


@task
def display_message(message):
    """Second task: receives task 1's output as its input."""
    print("Workflow message:", message)


@flow
def introduction_flow():
    """Main workflow: call tasks in dependency order."""
    message = prepare_message()
    display_message(message)


if __name__ == "__main__":
    introduction_flow()
